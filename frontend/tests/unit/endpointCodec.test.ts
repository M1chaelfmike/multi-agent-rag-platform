import { describe, expect, it } from 'vitest';
import { composeHostPort, composeMinio, composePostgres, endpointSpecs, parseHostPort, parseMinio, parsePostgres, parseUrlEndpoint, isIpv6 } from '../../src/features/settings/endpointCodec';

describe('PostgreSQL endpoint', () => {
  it.each([
    ['db:5432', 'db', 5432], ['agent-infra-postgres-1:5432', 'agent-infra-postgres-1', 5432],
    ['192.168.1.100:5432', '192.168.1.100', 5432], ['postgres.example.com:5432', 'postgres.example.com', 5432],
    ['[::1]:5432', '::1', 5432], ['[2001:db8::10]:6432', '2001:db8::10', 6432],
  ])('parses %s', (input, host, port) => {
    expect(parsePostgres(input)).toEqual({ ok: true, changes: { host, port } });
  });
  it('composes and round-trips including IPv6 brackets', () => {
    expect(composePostgres({ host: 'db', port: 5432 })).toBe('db:5432');
    expect(composePostgres({ host: '::1', port: 5432 })).toBe('[::1]:5432');
    for (const text of ['db:5432', '[::1]:5432', '10.0.0.1:15432']) {
      const parsed = parsePostgres(text);
      expect(parsed.ok && composePostgres(parsed.changes)).toBe(text);
    }
  });
  it('rejects invalid ports, protocols, credentials, ambiguous IPv6 and missing port', () => {
    for (const bad of ['db:0', 'db:65536', 'db:abc', 'postgres://db:5432', 'user:pw@db:5432', 'db:5432/x', '::1:5432', '[::1', '[::1]x', '', 'db']) {
      expect(parsePostgres(bad).ok, bad).toBe(false);
    }
    expect((parsePostgres('user:pw@db:5432') as { error: string }).error).toContain('用户名或密码');
  });
  it('never splits IPv6 on colons', () => {
    expect(parseHostPort('[::1]')).toEqual({ host: '::1' });
    expect(isIpv6('::1')).toBe(true);
    expect(isIpv6('1:2:3')).toBe(false);
    expect(isIpv6('::ffff:1.2.3.4')).toBe(true);
    expect(composeHostPort('::1', 5432)).toBe('[::1]:5432');
  });
  it('validates IPv4 octets', () => {
    expect('error' in parseHostPort('999.1.1.1:1')).toBe(true);
  });
});

describe('MinIO endpoint', () => {
  it('composes scheme from secure', () => {
    expect(composeMinio({ endpoint: 'minio:9000', secure: false })).toBe('http://minio:9000');
    expect(composeMinio({ endpoint: 'storage.example.com', secure: true })).toBe('https://storage.example.com');
  });
  it('derives secure from scheme (TLS conversion)', () => {
    expect(parseMinio('http://minio:9000', true)).toEqual({ ok: true, changes: { endpoint: 'minio:9000', secure: false } });
    expect(parseMinio('https://storage.example.com', false)).toEqual({ ok: true, changes: { endpoint: 'storage.example.com', secure: true } });
  });
  it('keeps secure when no scheme is typed and rejects others', () => {
    expect(parseMinio('minio:9000', true)).toEqual({ ok: true, changes: { endpoint: 'minio:9000', secure: true } });
    expect(parseMinio('ftp://minio:9000', false).ok).toBe(false);
    expect(parseMinio('https://minio:9000/bucket', false).ok).toBe(false);
    expect(parseMinio('http://key:secret@minio:9000', false).ok).toBe(false);
  });
});

describe('URL endpoints', () => {
  it('preserves provider base url paths', () => {
    expect(parseUrlEndpoint('https://api.siliconflow.cn/v1', 'base_url', { schemes: ['http', 'https'] }))
      .toEqual({ ok: true, changes: { base_url: 'https://api.siliconflow.cn/v1' } });
  });
  it('rejects credentials, query, bad scheme, and http for cloud', () => {
    const opts = { schemes: ['http', 'https'] };
    for (const bad of ['https://sk-abc@api.example.com/v1', 'https://u:p@h/v1', 'https://h/v1?api_key=x', 'ftp://h', 'h:80', 'https://h:99999']) {
      expect(parseUrlEndpoint(bad, 'u', opts).ok, bad).toBe(false);
    }
    expect(parseUrlEndpoint('http://h/v1', 'u', { ...opts, requireHttps: true }).ok).toBe(false);
  });
  it('supports grpc for Milvus only via its scheme list and IPv6 hosts', () => {
    expect(parseUrlEndpoint('grpc://milvus:19530', 'uri', { schemes: ['http', 'https', 'grpc', 'grpcs'] }).ok).toBe(true);
    expect(parseUrlEndpoint('grpc://milvus:19530', 'uri', { schemes: ['http', 'https'] }).ok).toBe(false);
    expect(parseUrlEndpoint('http://[::1]:19530', 'uri', { schemes: ['http'] }).ok).toBe(true);
  });
  it('allows empty only when declared (retrieval override)', () => {
    expect(parseUrlEndpoint('', 'b', { schemes: ['https'], allowEmpty: true }).ok).toBe(true);
    expect(parseUrlEndpoint('', 'b', { schemes: ['https'] }).ok).toBe(false);
  });
});

describe('endpoint specs', () => {
  it('maps config paths to bound specs and keeps underlying paths', () => {
    const paths = ['infrastructure.database.host', 'infrastructure.database.port', 'infrastructure.minio.endpoint', 'infrastructure.minio.secure',
      'infrastructure.milvus.uri', 'infrastructure.mineru.api_base_url', 'providers.providers.cloud.base_url', 'providers.providers.cloud.retrieval_override.base_url'];
    const specs = endpointSpecs(paths);
    expect(specs.map((spec) => spec.paths)).toEqual([
      ['infrastructure.database.host', 'infrastructure.database.port'], ['infrastructure.minio.endpoint', 'infrastructure.minio.secure'],
      ['infrastructure.milvus.uri'], ['infrastructure.mineru.api_base_url'], ['providers.providers.cloud.base_url'],
      ['providers.providers.cloud.retrieval_override.base_url']]);
    const pg = specs[0]!;
    expect(pg.compose({ 'infrastructure.database.host': 'db', 'infrastructure.database.port': 5432 })).toBe('db:5432');
    expect(pg.parse('[::1]:5432', {})).toEqual({ ok: true, changes: { 'infrastructure.database.host': '::1', 'infrastructure.database.port': 5432 } });
    expect(specs[5]!.label).toBe('Retrieval Endpoint');
  });
});
