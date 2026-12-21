"""Explicit registry deletion. The original row, identity and events are archived atomically.

No Provider calls, model-file deletion, cascading business deletion or binding changes.
The caller owns the transaction. The global default lock precedes identity/sibling locks.
"""
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from app.services import default_models, model_directory as directory
from app.services.canonical_model_management import _locked_canonical
from app.services.model_availability import DirectoryError

# Names are a fixed allowlist, never interpolated from requests. Protect JSON
# snapshot references as well as the database's existing foreign keys.
DEPENDENCY_TABLES = (
    'agent_node_model_profiles', 'auto_index_requests', 'knowledge_base_embedding_configs',
    'knowledge_base_embedding_rebuilds', 'knowledge_base_reranker_bindings',
    'knowledge_base_vector_indexes', 'processing_run_model_configs', 'processing_runs',
    'vector_index_jobs', 'vector_index_model_configs',
)
BLOCKING_COUNTS = ('bound_knowledge_bases', 'active_vector_indexes', 'active_processing_runs',
                   'active_index_jobs', 'active_rebuild_jobs', 'pending_auto_index_requests',
                   'other_dependent_tasks', 'agent_node_profiles')


async def require_archive(conn):
    if not (await conn.execute(text("SELECT to_regclass('public.model_registry_archive') IS NOT NULL"))).scalar_one():
        raise DirectoryError('MODEL_DELETE_MIGRATION_REQUIRED', 503)


async def _impact(conn, identity, row, caption):
    impact = await directory.disable_impact(conn, row['id'])
    counts = {key: int(impact['counts'][key]) for key in BLOCKING_COUNTS}
    for key in ('documents', 'embedding_builds', 'index_versions', 'processing_runs_total',
                'historical_index_jobs', 'historical_rebuilds'):
        counts[key] = int(impact['counts'].get(key, 0))
    counts['default_bindings'] = len(impact['global_default_slots']) + sum(
        bool(r['is_default']) for r in [row, caption] if r is not None)
    blockers = {key: count for key, count in counts.items() if count > 0}
    return {'model_id': str(row['id']), 'row_version': row['row_version'],
            'impact_digest': directory.fingerprint({'operation': 'delete_model_v1',
                'identity_version': identity['row_version'], 'impact': impact['impact_digest'],
                'blockers': blockers, 'caption': str(caption['id']) if caption else None}),
            'blockers': blockers, 'can_delete': not blockers,
            'includes_vision': caption is not None}


async def deletion_impact(conn, model_id):
    await require_archive(conn)
    initial = await directory.get_model(conn, model_id)
    identity, row, caption = await _locked_canonical(conn, model_id, initial['row_version'])
    return await _impact(conn, identity, row, caption)


async def delete_model(conn, model_id, actor, payload):
    await require_archive(conn)
    # The default writers use the same singleton -> identity -> row order.
    await default_models._load_row(conn, lock=True)
    identity, row, caption = await _locked_canonical(conn, model_id, payload.row_version)
    # Refuse rather than wait while other transactions write dependencies.
    # Existing durable admission takes shared registry row locks before persisting snapshots.
    try:
        await conn.execute(text('LOCK TABLE ' + ', '.join(DEPENDENCY_TABLES) + ' IN SHARE ROW EXCLUSIVE MODE NOWAIT'))
    except DBAPIError as exc:
        if getattr(exc.orig, 'sqlstate', None) == '55P03':
            raise DirectoryError('MODEL_DELETE_BUSY', 409) from None
        raise
    impact = await _impact(conn, identity, row, caption)
    if not impact['can_delete']:
        raise DirectoryError('MODEL_DELETE_REFERENCED', 409)
    if impact['impact_digest'] != payload.expected_impact_digest:
        raise DirectoryError('MODEL_DELETE_IMPACT_CHANGED', 409)
    # Keep exact JSON representations of the registry row, identity and every event.
    # Existing event FK remains unchanged. Move history before deleting its source.
    ids = [r['id'] for r in [row, caption] if r is not None]
    for mid in ids:
        await directory.record_event(conn, mid, actor, 'deleted', details={'operation': 'canonical_delete'})
        result = await conn.execute(text("""INSERT INTO model_registry_archive(model_id,snapshot)
            SELECT r.id, jsonb_build_object('registry',to_jsonb(r),'identity',to_jsonb(i),
                'events', COALESCE((SELECT jsonb_agg(to_jsonb(e) ORDER BY e.created_at,e.id)
                                    FROM model_registry_events e WHERE e.model_id=r.id),'[]'::jsonb))
            FROM model_registry r JOIN model_identities i ON i.id=r.identity_id WHERE r.id=:id"""), {'id': mid})
        if result.rowcount != 1:
            raise DirectoryError('MODEL_DELETE_ARCHIVE_FAILED', 409)
        await conn.execute(text('DELETE FROM model_registry_events WHERE model_id=:id'), {'id': mid})
        await conn.execute(text('DELETE FROM model_registry WHERE id=:id'), {'id': mid})
    await conn.execute(text('DELETE FROM model_identities WHERE id=:id'), {'id': identity['id']})
    return {'deleted': True, 'model_id': str(model_id)}
