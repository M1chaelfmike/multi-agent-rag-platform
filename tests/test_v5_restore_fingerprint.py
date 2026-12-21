"""Restore-only 0017 comparison. Fixtures use the PostgreSQL 17 deparse forms."""
import unittest

from scripts.verify_v5_restore import compare_objects


WHOLE = "((status)::text = ANY ((ARRAY['pending'::character varying, 'waiting'::character varying])::text[]))"
ELEMENTS = "((status)::text = ANY (ARRAY[('pending'::character varying)::text, ('waiting'::character varying)::text]))"
CHECK = ("c", "auto_index_requests", "status_check")
INDEX = ("index", "auto_index_requests", "ix_auto_index_due")
PREFIX = "CREATE INDEX ix_auto_index_due ON public.auto_index_requests USING btree (next_attempt_at, created_at) WHERE "
COLUMNS = {"auto_index_requests": {"status": (1043, 36, 100)}}


def objects(expr):
    return {CHECK: ("CHECK (" + expr + ")", True, ()),
            INDEX: (PREFIX + expr, True, (False,))}


class RestoreEquivalence(unittest.TestCase):
    def test_actual_any_and_index(self):
        result = compare_objects(objects(WHOLE), objects(ELEMENTS), COLUMNS)
        self.assertEqual(result[CHECK], [("= ANY", 32, ("pending", "waiting"))])
        self.assertEqual(result[CHECK], result[INDEX])
        self.assertEqual(compare_objects(objects(WHOLE), objects(WHOLE), COLUMNS), {})

    def test_nested_any_and_all(self):
        def composite(expr):
            return "(" + expr + " AND ((NOT enabled) OR " + expr.replace("= ANY", "<> ALL") + "))"
        result = compare_objects(objects(composite(WHOLE)), objects(composite(ELEMENTS)), COLUMNS)
        self.assertEqual([x[0] for x in result[CHECK]], ["= ANY", "<> ALL"])

    def reject(self, key, old, new):
        target = objects(ELEMENTS)
        definition, valid, metadata = target[key]
        target[key] = (definition.replace(old, new), valid, metadata)
        with self.assertRaises(ValueError):
            compare_objects(objects(WHOLE), target, COLUMNS)

    def test_changed_allowed_value(self):
        self.reject(CHECK, "waiting", "active")

    def test_changed_index_condition_or_key(self):
        self.reject(INDEX, "= ANY", "<> ALL")
        self.reject(INDEX, "created_at", "status")
        self.reject(INDEX, "CREATE INDEX", "CREATE UNIQUE INDEX")

    def test_wrong_cast(self):
        self.reject(CHECK, ")::text,", ")::integer,")
        self.reject(INDEX, "character varying", "character varying(1)")

    def test_null_semantics(self):
        self.reject(CHECK, ELEMENTS, "(status IS NOT NULL AND " + ELEMENTS + ")")
        self.reject(INDEX, "('waiting'::character varying)::text", "NULL::text")

    def test_missing_invalid_unvalidated_and_changed_metadata(self):
        for key in (INDEX, CHECK):
            for change in ("missing", "invalid", "metadata"):
                with self.subTest(key=key, change=change), self.assertRaises(ValueError):
                    target = objects(ELEMENTS)
                    ddl, _, metadata = target.pop(key)
                    if change != "missing":
                        target[key] = (ddl, change != "invalid", metadata if change == "invalid" else (True,))
                    compare_objects(objects(WHOLE), target, COLUMNS)

    def test_unknown_change_or_nonliteral(self):
        self.reject(CHECK, "(status)::text", "lower((status)::text)")
        with self.assertRaises(ValueError):
            compare_objects(objects(WHOLE.replace("'pending'", "other_column")),
                            objects(ELEMENTS.replace("'pending'", "other_column")), COLUMNS)

    def test_unexpected_type_typmod_or_collation(self):
        for column in ((25, 36, 100), (1043, -1, 100), (1043, 36, 950)):
            with self.subTest(column=column), self.assertRaises(ValueError):
                compare_objects(objects(WHOLE), objects(ELEMENTS),
                                {"auto_index_requests": {"status": column}})
