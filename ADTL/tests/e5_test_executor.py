"""E5 程序执行器 / provider / 适配器 / 评测骨架的单元测试（toy 数据，不读真实数据集）。

运行::

    .venv/bin/python -m pytest tests/e5_test_executor.py -q
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from adtl.e5.adapters import (  # noqa: E402
    CompositeCapabilityProvider,
    ImagePrediction,
    PredictionTableProvider,
    build_cluster_provider,
    build_expert_provider,
    convert_native_prediction_dumps,
    labels_from_logits,
    num_objects_by_image_from_derived,
    postprocess_image_heads,
    postprocess_query_heads,
    predictions_from_native_rows,
    spatial_from_logits,
)
from adtl.e5.evaluate import evaluate_qa, run_predictions  # noqa: E402
from adtl.e5.oracle import GTOracleProvider, GTTables, evidence_from_record, objects_by_index  # noqa: E402
from adtl.e5.program_executor import (  # noqa: E402
    ExecutionError,
    ProgramExecutor,
    answer_type_for_program,
    summarize_program_capabilities,
    validate_program,
)
from adtl.e5.protocols import (  # noqa: E402
    CapabilityMissingError,
    ImageEvidence,
    InvalidPredictionError,
)

# ---------------------------------------------------------------------------
# toy 场景（5 个物体；x/y 坐标互不相同，便于构造 2-bit 空间关系）
# ---------------------------------------------------------------------------
POSITIONS = [(100, 100), (200, 300), (300, 500), (400, 200), (500, 400)]
COLOR_LABELS = ("red", "blue", "red", "green", "blue")
SHAPE_LABELS = ("cube", "sphere", "sphere", "cube", "cylinder")
SIZE_LABELS = ("large", "small", "large", "small", "large")
MATERIAL_LABELS = ("metal", "rubber", "rubber", "metal", "metal")


def toy_spatial():
    n = len(POSITIONS)
    out = []
    for i in range(n):
        row = []
        for j in range(n):
            if i == j:
                row.append((0, 0, 0, 0))
                continue
            xi, yi = POSITIONS[i]
            xj, yj = POSITIONS[j]
            # left/right/front/behind（toy 约定 target 相对 reference；front=像素 y 更大）
            row.append((int(xj < xi), int(xj > xi), int(yj > yi), int(yj < yi)))
        out.append(tuple(row))
    return tuple(out)


def toy_tables() -> GTTables:
    return GTTables(
        partition="val-dev",
        n_objects={0: 5},
        colors={0: COLOR_LABELS},
        shapes={0: SHAPE_LABELS},
        spatial={0: toy_spatial()},
    )


def toy_evidence() -> ImageEvidence:
    boxes = tuple(
        (float(x - 10), float(y - 10), float(x + 10), float(y + 10)) for x, y in POSITIONS
    )
    return ImageEvidence(
        image_index=0,
        boxes=boxes,
        sizes=SIZE_LABELS,
        materials=MATERIAL_LABELS,
    )


def node(function, inputs=(), values=()):
    return {"function": function, "inputs": list(inputs), "value_inputs": list(values)}


def chain(*steps):
    """按顺序把每个 step 挂到前一个节点上：steps 为 (function, values) 或 dict。"""
    program = []
    prev = None
    for step in steps:
        if isinstance(step, dict):
            program.append(step)
            prev = len(program) - 1
            continue
        function, values = step
        inputs = [] if prev is None else [prev]
        program.append(node(function, inputs, values))
        prev = len(program) - 1
    return program


def execute(program, provider=None, count_source="head", evidence=None, qa_id="toy:0"):
    provider = provider or GTOracleProvider(toy_tables())
    evidence = evidence or toy_evidence()
    return ProgramExecutor(provider, count_source=count_source).execute(
        program, evidence, qa_id=qa_id
    )


class ToyProvider:
    """固定标签 + 符号 count/exist 的 provider（模拟完美预测表）。"""

    def __init__(self, colors=None, shapes=None, spatial=None, name="toy"):
        self.name = name
        self.colors = tuple(colors) if colors is not None else COLOR_LABELS
        self.shapes = tuple(shapes) if shapes is not None else SHAPE_LABELS
        self.spatial = spatial if spatial is not None else toy_spatial()
        self.count_calls = []
        self.exist_calls = []

    def color_labels(self, evidence):
        return self.colors

    def shape_labels(self, evidence):
        return self.shapes

    def spatial_labels(self, evidence):
        return self.spatial

    def predict_count(self, evidence, query):
        self.count_calls.append(query)
        base = GTOracleProvider(toy_tables())
        program = list(query.condition_program) + [
            {"function": "count", "inputs": [query.condition_root], "value_inputs": []}
        ]
        return ProgramExecutor(base, count_source="set").execute(
            program, toy_evidence(), qa_id=query.qa_id
        ).raw_value

    def predict_exist(self, evidence, query):
        self.exist_calls.append(query)
        base = GTOracleProvider(toy_tables())
        program = list(query.condition_program) + [
            {"function": "exist", "inputs": [query.condition_root], "value_inputs": []}
        ]
        return ProgramExecutor(base, count_source="set").execute(
            program, toy_evidence(), qa_id=query.qa_id
        ).raw_value


class StaticValidationTests(unittest.TestCase):
    def test_valid_program_types(self):
        program = chain(("scene", ()), ("filter_color", ("red",)), ("count", ()))
        types = validate_program(program)
        self.assertEqual(types, ["objects", "objects", "int"])
        self.assertEqual(answer_type_for_program(program), "number")

    def test_unknown_function(self):
        program = [node("magic", (), ())]
        with self.assertRaises(ExecutionError) as ctx:
            validate_program(program)
        self.assertEqual(ctx.exception.category, "unknown_function")

    def test_bad_input_index(self):
        program = [node("scene", (), ()), node("count", (5,), ())]
        with self.assertRaises(ExecutionError) as ctx:
            validate_program(program)
        self.assertEqual(ctx.exception.category, "bad_program")

    def test_type_error_static(self):
        program = chain(("scene", ()), ("query_color", ()))
        program.append(node("count", (1,), ()))  # count 需要 objects，但 node1 是 color
        with self.assertRaises(ExecutionError) as ctx:
            validate_program(program)
        self.assertEqual(ctx.exception.category, "type_error")

    def test_bad_filter_value(self):
        program = chain(("scene", ()), ("filter_size", ("huge",)))
        with self.assertRaises(ExecutionError) as ctx:
            validate_program(program)
        self.assertEqual(ctx.exception.category, "bad_program")

    def test_unused_bad_node_still_validated(self):
        # 即使坏节点不参与最终答案，也必须被静态校验发现
        program = chain(("scene", ()), ("count", ()))
        program.append(node("bogus", (), ()))
        with self.assertRaises(ExecutionError) as ctx:
            validate_program(program)
        self.assertEqual(ctx.exception.category, "unknown_function")


class ExecutorSemanticsTests(unittest.TestCase):
    def test_filter_query_all_attributes(self):
        provider = GTOracleProvider(toy_tables())
        # large + metal + cube → object 0 → red
        program = chain(
            ("scene", ()),
            ("filter_size", ("large",)),
            ("filter_material", ("metal",)),
            ("filter_shape", ("cube",)),
            ("unique", ()),
            ("query_color", ()),
        )
        self.assertEqual(execute(program, provider).answer, "red")
        # query_shape / query_size / query_material（后两者为 oracle 上下文）
        program = chain(
            ("scene", ()),
            ("filter_size", ("small",)),
            ("filter_material", ("metal",)),
            ("unique", ()),
            ("query_shape", ()),
        )
        self.assertEqual(execute(program, provider).answer, "cube")
        for attr, expected in (("size", "large"), ("material", "metal")):
            program = chain(
                ("scene", ()),
                ("filter_shape", ("cylinder",)),
                ("unique", ()),
                (f"query_{attr}", ()),
            )
            self.assertEqual(execute(program, provider).answer, expected)

    def test_relate_direction_target_relative_to_reference(self):
        provider = GTOracleProvider(toy_tables())
        # cylinder is object 4 at x=500; things left of it = objects 0..3
        program = chain(
            ("scene", ()),
            ("filter_shape", ("cylinder",)),
            ("unique", ()),
            ("relate", ("left",)),
            ("filter_shape", ("sphere",)),
            ("count", ()),
        )
        self.assertEqual(execute(program, provider).answer, "2")
        # nothing to the right of object 4
        program = chain(
            ("scene", ()),
            ("filter_shape", ("cylinder",)),
            ("unique", ()),
            ("relate", ("right",)),
            ("count", ()),
        )
        self.assertEqual(execute(program, provider).answer, "0")
        # relation of pair (0,4): 4 is right of and in front of 0
        self.assertEqual(tuple(toy_spatial()[0][4]), (0, 1, 1, 0))
        program = chain(
            ("scene", ()),
            ("filter_shape", ("cube",)),
            ("filter_color", ("red",)),
            ("unique", ()),
            ("relate", ("right",)),
            ("count", ()),
        )
        self.assertEqual(execute(program, provider).answer, "4")

    def test_same_functions(self):
        provider = GTOracleProvider(toy_tables())
        # same_color from the blue cylinder (obj4) → other blue obj1 (sphere)
        program = chain(
            ("scene", ()),
            ("filter_shape", ("cylinder",)),
            ("unique", ()),
            ("same_color", ()),
            ("query_shape", ()),
        )
        self.assertEqual(execute(program, provider).answer, "sphere")
        # same_shape from green cube (obj3) → other cube obj0 (red)
        program = chain(
            ("scene", ()),
            ("filter_color", ("green",)),
            ("unique", ()),
            ("same_shape", ()),
            ("query_color", ()),
        )
        self.assertEqual(execute(program, provider).answer, "red")
        # same_size from large cylinder (obj4) → other large {0,2}
        program = chain(
            ("scene", ()),
            ("filter_shape", ("cylinder",)),
            ("unique", ()),
            ("same_size", ()),
            ("count", ()),
        )
        self.assertEqual(execute(program, provider).answer, "2")
        # same_material from metal cylinder (obj4) → other metal {0,3}
        program = chain(
            ("scene", ()),
            ("filter_shape", ("cylinder",)),
            ("unique", ()),
            ("same_material", ()),
            ("count", ()),
        )
        self.assertEqual(execute(program, provider).answer, "2")

    def test_union_and_intersect(self):
        provider = GTOracleProvider(toy_tables())
        # {red} ∪ {cylinder} = {0,2} ∪ {4} = 3 objects
        program = [
            node("scene", (), ()),
            node("filter_color", (0,), ("red",)),
            node("scene", (), ()),
            node("filter_shape", (2,), ("cylinder",)),
            node("union", (1, 3), ()),
            node("count", (4,), ()),
        ]
        self.assertEqual(execute(program, provider).answer, "3")
        # {red} ∩ {sphere} = {2} → red
        program = [
            node("scene", (), ()),
            node("filter_color", (0,), ("red",)),
            node("scene", (), ()),
            node("filter_shape", (2,), ("sphere",)),
            node("intersect", (1, 3), ()),
            node("unique", (4,), ()),
            node("query_color", (5,), ()),
        ]
        self.assertEqual(execute(program, provider).answer, "red")

    def test_exist_and_comparisons(self):
        provider = GTOracleProvider(toy_tables())
        # exist of small objects {1,3}
        program = chain(("scene", ()), ("filter_size", ("small",)), ("exist", ()))
        self.assertEqual(execute(program, provider).answer, "yes")
        # exist of purple objects → no
        program = chain(("scene", ()), ("filter_color", ("purple",)), ("exist", ()))
        self.assertEqual(execute(program, provider).answer, "no")

        # 2 vs 2 (red vs sphere)
        red_count = [
            node("scene", (), ()),
            node("filter_color", (0,), ("red",)),
            node("count", (1,), ()),
        ]
        sphere_count = [
            node("scene", (), ()),
            node("filter_shape", (3,), ("sphere",)),
            node("count", (4,), ()),
        ]
        program = red_count + sphere_count + [node("equal_integer", (2, 5), ())]
        self.assertEqual(execute(program, provider).answer, "yes")
        # 2 vs 1 (red vs cylinder) → greater yes, less no, equal no
        base = red_count + [
            node("scene", (), ()),
            node("filter_shape", (3,), ("cylinder",)),
            node("count", (4,), ()),
        ]
        program = base + [node("greater_than", (2, 5), ())]
        self.assertEqual(execute(program, provider).answer, "yes")
        program = base + [node("less_than", (2, 5), ())]
        self.assertEqual(execute(program, provider).answer, "no")
        program = base + [node("equal_integer", (2, 5), ())]
        self.assertEqual(execute(program, provider).answer, "no")

    def test_equal_attribute_functions(self):
        provider = GTOracleProvider(toy_tables())

        def two_queries(attr, values_a, values_b, equality):
            return [
                node("scene", (), ()),
                node("filter_color", (0,), ("red",)),
                node("filter_shape", (1,), ("cube",)),
                node("unique", (2,), ()),
                node(f"query_{attr}", (3,), ()),
                node("scene", (), ()),
                node("filter_color", (5,), ("red",)),
                node("filter_shape", (6,), ("sphere",)),
                node("unique", (7,), ()),
                node(f"query_{attr}", (8,), ()),
                node(equality, (4, 9), ()),
            ]

        self.assertEqual(execute(two_queries("color", None, None, "equal_color"), provider).answer, "yes")
        self.assertEqual(execute(two_queries("shape", None, None, "equal_shape"), provider).answer, "no")
        self.assertEqual(execute(two_queries("size", None, None, "equal_size"), provider).answer, "yes")
        # red cube metal vs red sphere rubber → material different
        self.assertEqual(execute(two_queries("material", None, None, "equal_material"), provider).answer, "no")

    def test_count_head_vs_set_agreement_and_query_spec(self):
        programs = [
            chain(("scene", ()), ("filter_color", ("red",)), ("count", ())),
            chain(("scene", ()), ("filter_shape", ("cylinder",)), ("unique", ()), ("same_size", ()), ("count", ())),
            chain(("scene", ()), ("filter_color", ("blue",)), ("exist", ())),
        ]
        for program in programs:
            head = execute(program, ToyProvider(), count_source="head")
            symbolic = execute(program, ToyProvider(), count_source="set")
            self.assertEqual(head.answer, symbolic.answer)

        provider = ToyProvider()
        # comparison question: two count nodes (indices 2 and 5)
        program = [
            node("scene", (), ()),
            node("filter_color", (0,), ("red",)),
            node("count", (1,), ()),
            node("scene", (), ()),
            node("filter_shape", (3,), ("cylinder",)),
            node("count", (4,), ()),
            node("greater_than", (2, 5), ()),
        ]
        execute(program, provider, count_source="head", qa_id="toy:cmp")
        self.assertEqual(len(provider.count_calls), 2)
        calls = {q.node_index: q for q in provider.count_calls}
        self.assertEqual(set(calls), {2, 5})
        for q in provider.count_calls:
            self.assertEqual(q.qa_id, "toy:cmp")
            self.assertEqual(q.op, "count")
            # 条件子程序自包含、合法，且最后一个节点是物体集合
            types = validate_program(list(q.condition_program))
            self.assertEqual(types[-1], "objects")
            self.assertEqual(q.condition_root, len(q.condition_program) - 1)

    def test_head_mode_is_lazy_for_count_prefix(self):
        # count 头的条件里有 unique；即使前置集合在预测下不唯一，D 头仍应直接作答
        bad = ToyProvider(colors=("green", "green", "green", "green", "green"), name="all-green")
        program = chain(
            ("scene", ()),
            ("filter_color", ("green",)),
            ("unique", ()),
            ("same_shape", ()),
            ("count", ()),
        )
        # count 头直接给出（toy 中完美 count）：GT green=obj3(cube)，same_shape={obj0} → 1
        result = execute(program, bad, count_source="head")
        self.assertEqual(result.answer, "1")
        # set 模式先用坏颜色预测求集合 → 5 个 green → unique 失败
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, bad, count_source="set")
        self.assertEqual(ctx.exception.category, "unique_violation")


class FailureModeTests(unittest.TestCase):
    def test_unique_violation_from_prediction(self):
        bad = ToyProvider(colors=("red", "red", "red", "red", "red"))
        program = chain(("scene", ()), ("filter_color", ("red",)), ("unique", ()), ("query_shape", ()))
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, bad)
        self.assertEqual(ctx.exception.category, "unique_violation")
        self.assertEqual(ctx.exception.node, 2)

    def test_capability_missing(self):
        class NoCountProvider(ToyProvider):
            def predict_count(self, evidence, query):
                raise CapabilityMissingError("no count head")

        program = chain(("scene", ()), ("count", ()))
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, NoCountProvider())
        self.assertEqual(ctx.exception.category, "capability_missing")

        class NotImplementedProvider(ToyProvider):
            def predict_exist(self, evidence, query):
                raise NotImplementedError("no exist head")

        program = chain(("scene", ()), ("exist", ()))
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, NotImplementedProvider())
        self.assertEqual(ctx.exception.category, "capability_missing")

    def test_oracle_context_missing(self):
        evidence = ImageEvidence(image_index=0, boxes=toy_evidence().boxes, sizes=None, materials=None)
        program = chain(("scene", ()), ("filter_size", ("large",)), ("count", ()))
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, ToyProvider(), evidence=evidence, count_source="set")
        self.assertEqual(ctx.exception.category, "oracle_context_missing")
        # count 头模式（默认）不执行前缀，因此不会触发 size oracle 缺失
        self.assertEqual(execute(program, ToyProvider(), evidence=evidence).answer, "3")

    def test_invalid_prediction_shapes_and_values(self):
        class BadColor(ToyProvider):
            def color_labels(self, evidence):
                return ("red", "blue")  # 长度不匹配

        program = chain(("scene", ()), ("filter_color", ("red",)), ("count", ()))
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, BadColor(), count_source="set")
        self.assertEqual(ctx.exception.category, "invalid_prediction")

        class UnknownLabel(ToyProvider):
            def shape_labels(self, evidence):
                return ("cube", "sphere", "sphere", "cube", "hexagon")

        program = chain(("scene", ()), ("filter_shape", ("cube",)), ("count", ()))
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, UnknownLabel(), count_source="set")
        self.assertEqual(ctx.exception.category, "invalid_prediction")

        class BadSpatial(ToyProvider):
            def spatial_labels(self, evidence):
                return (((0, 1, 0),),)  # 形状不对

        program = chain(
            ("scene", ()),
            ("filter_shape", ("cylinder",)),
            ("unique", ()),
            ("relate", ("left",)),
            ("count", ()),
        )
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, BadSpatial(), count_source="set")
        self.assertEqual(ctx.exception.category, "invalid_prediction")

        class BadCount(ToyProvider):
            def predict_count(self, evidence, query):
                return 11

        program = chain(("scene", ()), ("count", ()))
        with self.assertRaises(ExecutionError) as ctx:
            execute(program, BadCount())
        self.assertEqual(ctx.exception.category, "invalid_prediction")


class AdapterAndEvaluationTests(unittest.TestCase):
    def _write_predictions(self, directory: Path, *, flip_color_obj: int | None = None):
        colors = list(COLOR_LABELS)
        if flip_color_obj is not None:
            colors[flip_color_obj] = "yellow"
        image_row = {
            "image_index": 0,
            "color": colors,
            "shape": list(SHAPE_LABELS),
            "spatial": [[list(bits) for bits in row] for row in toy_spatial()],
        }
        # count node indices for the toy QA programs used below
        query_rows = [
            {"id": "toy:count", "counts": {"2": 2}, "exists": {}},
            {"id": "toy:color", "counts": {}, "exists": {}},
        ]
        img_path = directory / "image_predictions.jsonl"
        qry_path = directory / "query_predictions.jsonl"
        with open(img_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(image_row) + "\n")
        with open(qry_path, "w", encoding="utf-8") as handle:
            for row in query_rows:
                handle.write(json.dumps(row) + "\n")
        return img_path, qry_path

    def test_prediction_table_provider_and_evaluate(self):
        qa_records = [
            {
                "id": "toy:count",
                "image_index": 0,
                "question": "How many red objects are there?",
                "answer": "2",
                "answer_type": "number",
                "R": ["color", "count"],
                "program": [
                    node("scene", (), ()),
                    node("filter_color", (0,), ("red",)),
                    node("count", (1,), ()),
                ],
            },
            {
                "id": "toy:color",
                "image_index": 0,
                "question": "What is the color of the large metal cube?",
                "answer": "red",
                "answer_type": "color",
                "R": ["color", "shape"],
                "program": [
                    node("scene", (), ()),
                    node("filter_size", (0,), ("large",)),
                    node("filter_material", (1,), ("metal",)),
                    node("filter_shape", (2,), ("cube",)),
                    node("unique", (3,), ()),
                    node("query_color", (4,), ()),
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            img_path, qry_path = self._write_predictions(directory)
            provider = build_expert_provider(
                image_predictions_path=img_path,
                query_predictions_path=qry_path,
                name="toy-expert",
            )
            metrics, failures = evaluate_qa(
                qa_records,
                provider,
                {0: toy_evidence()},
                count_source="head",
                provider_kind="predictions",
                oracle_diagnostic=False,
            )
            self.assertEqual(metrics["n_total"], 2)
            self.assertEqual(metrics["n_correct"], 2)
            self.assertEqual(metrics["exact_match"], 1.0)
            self.assertEqual(failures, [])
            self.assertFalse(metrics["oracle_diagnostic"])
            self.assertEqual(metrics["result_kind"], "model_result")
            self.assertEqual(metrics["by_answer_type"]["number"]["n"], 1)
            self.assertEqual(metrics["by_answer_type"]["color"]["n"], 1)
            self.assertEqual(metrics["R_vs_program_capabilities"]["mismatches"], 0)

            # 翻转一个颜色预测：answer_type=color 的题答错，count 头的题仍正确
            img_path2, qry_path2 = self._write_predictions(
                directory, flip_color_obj=0
            )
            provider2 = build_expert_provider(
                image_predictions_path=img_path2,
                query_predictions_path=qry_path2,
                name="toy-expert-bad",
            )
            metrics2, failures2 = evaluate_qa(
                qa_records,
                provider2,
                {0: toy_evidence()},
                count_source="head",
                provider_kind="predictions",
                oracle_diagnostic=False,
            )
            self.assertEqual(metrics2["n_correct"], 1)
            self.assertEqual(metrics2["n_wrong_answers"], 1)
            self.assertEqual(len(failures2), 1)
            self.assertEqual(failures2[0]["category"], "wrong_answer")
            self.assertEqual(failures2[0]["id"], "toy:color")

    def test_gt_oracle_evaluate_metrics(self):
        qa_records = [
            {
                "id": "toy:count",
                "image_index": 0,
                "question": "How many red objects are there?",
                "answer": "2",
                "answer_type": "number",
                "R": ["color", "count"],
                "program": [
                    node("scene", (), ()),
                    node("filter_color", (0,), ("red",)),
                    node("count", (1,), ()),
                ],
            },
            {
                "id": "toy:exist",
                "image_index": 0,
                "question": "Are there any spheres left of the cylinder?",
                "answer": "yes",
                "answer_type": "boolean",
                "R": ["shape", "spatial", "count"],
                "program": [
                    node("scene", (), ()),
                    node("filter_shape", (0,), ("cylinder",)),
                    node("unique", (1,), ()),
                    node("relate", (2,), ("left",)),
                    node("filter_shape", (3,), ("sphere",)),
                    node("exist", (4,), ()),
                ],
            },
            {
                "id": "toy:shape",
                "image_index": 0,
                "question": "What shape is the small rubber thing?",
                "answer": "sphere",
                "answer_type": "shape",
                "R": ["shape"],
                "program": [
                    node("scene", (), ()),
                    node("filter_size", (0,), ("small",)),
                    node("filter_material", (1,), ("rubber",)),
                    node("unique", (2,), ()),
                    node("query_shape", (3,), ()),
                ],
            },
        ]
        provider = GTOracleProvider(toy_tables())
        metrics, failures = evaluate_qa(
            qa_records,
            provider,
            {0: toy_evidence()},
            count_source="head",
            provider_kind="gt-oracle",
            oracle_diagnostic=True,
        )
        self.assertEqual(failures, [])
        self.assertEqual(metrics["n_total"], 3)
        self.assertEqual(metrics["exact_match"], 1.0)
        self.assertTrue(metrics["oracle_diagnostic"])
        self.assertEqual(metrics["result_kind"], "oracle_upper_bound_diagnostic")
        self.assertEqual(metrics["by_R"]["color+count"]["n"], 1)
        self.assertEqual(metrics["by_R"]["shape+spatial+count"]["n"], 1)
        self.assertEqual(metrics["by_R"]["shape"]["n"], 1)
        self.assertEqual(metrics["by_R_size"]["triple"]["n"], 1)
        self.assertEqual(metrics["by_R_size"]["single"]["n"], 1)
        self.assertEqual(metrics["by_R_size"]["pair"]["n"], 1)
        self.assertEqual(metrics["by_answer_type"]["number"]["exact_match"], 1.0)
        self.assertEqual(metrics["function_coverage"]["unknown_functions_used"], [])
        # count_source="set" 也应一致
        metrics_set, failures_set = evaluate_qa(
            qa_records,
            provider,
            {0: toy_evidence()},
            count_source="set",
            provider_kind="gt-oracle",
            oracle_diagnostic=True,
        )
        self.assertEqual(failures_set, [])
        self.assertEqual(metrics_set["exact_match"], 1.0)

    def test_query_prediction_missing_classified(self):
        qa_records = [
            {
                "id": "missing:qa",
                "image_index": 0,
                "question": "How many red objects are there?",
                "answer": "2",
                "answer_type": "number",
                "R": ["color", "count"],
                "program": [
                    node("scene", (), ()),
                    node("filter_color", (0,), ("red",)),
                    node("count", (1,), ()),
                ],
            }
        ]
        provider = PredictionTableProvider(
            image_predictions={
                0: ImagePrediction(
                    image_index=0,
                    color=COLOR_LABELS,
                    shape=SHAPE_LABELS,
                    spatial=toy_spatial(),
                )
            },
            query_predictions={},
            name="missing",
        )
        metrics, failures = evaluate_qa(
            qa_records, provider, {0: toy_evidence()}, provider_kind="predictions"
        )
        self.assertEqual(metrics["n_execution_failures"], 1)
        self.assertEqual(failures[0]["category"], "missing_prediction")
        self.assertEqual(metrics["failure_categories"], {"missing_prediction": 1})

    def test_adapter_logits_postprocess(self):
        # one-hot logits → labels
        color_logits = [[1.0 if c == COLOR_LABELS[i] else 0.0 for c in
                         ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow")]
                        for i in range(5)]
        self.assertEqual(
            labels_from_logits(
                color_logits,
                ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow"),
            ),
            COLOR_LABELS,
        )
        spatial_logits = [[[100.0 if bit else -100.0 for bit in pair] for pair in row]
                          for row in toy_spatial()]
        self.assertEqual(spatial_from_logits(spatial_logits), toy_spatial())
        out = postprocess_image_heads(
            color_logits=color_logits,
            shape_logits=[[1.0 if s == SHAPE_LABELS[i] else 0.0 for s in
                           ("cube", "sphere", "cylinder")] for i in range(5)],
            spatial_logits=spatial_logits,
        )
        self.assertEqual(tuple(out["color"]), COLOR_LABELS)
        self.assertEqual(tuple(out["shape"]), SHAPE_LABELS)
        self.assertEqual(tuple(tuple(tuple(bits) for bits in row) for row in out["spatial"]), toy_spatial())
        q = postprocess_query_heads(count_logits=[0.0] * 2 + [9.0] + [0.0] * 8, exist_logits=[0.0, 3.0])
        self.assertEqual(q["count"], 2)
        self.assertTrue(q["exist"])

    def test_parse_logit_rows_in_tables(self):
        from adtl.e5.adapters import load_image_predictions, load_query_predictions

        color_logits = [[1.0 if c == COLOR_LABELS[i] else 0.0 for c in
                         ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow")]
                        for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            image_path = directory / "images.jsonl"
            query_path = directory / "queries.jsonl"
            with open(image_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"image_index": 0, "color_logits": color_logits}) + "\n"
                )
            with open(query_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"id": "q1", "counts": {"4": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}}) + "\n"
                )
            images = load_image_predictions(image_path)
            queries = load_query_predictions(query_path)
            self.assertEqual(images[0].color, COLOR_LABELS)
            self.assertEqual(queries["q1"].counts[4], 2)

    def test_cluster_composite_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            img_path, qry_path = self._write_predictions(directory)
            full = build_expert_provider(img_path, qry_path, name="full")
            cluster = build_cluster_provider(
                color=full, shape=full, spatial=full, count=full, name="cluster"
            )
            self.assertIsInstance(cluster, CompositeCapabilityProvider)
            program = [
                node("scene", (), ()),
                node("filter_color", (0,), ("red",)),
                node("count", (1,), ()),
            ]
            result = ProgramExecutor(cluster, count_source="head").execute(
                program, toy_evidence(), qa_id="toy:count"
            )
            self.assertEqual(result.answer, "2")

            class OnlyColor:
                def color_labels(self, evidence):
                    return COLOR_LABELS

            class OnlyShape:
                def shape_labels(self, evidence):
                    return SHAPE_LABELS

            class OnlySpatial:
                def spatial_labels(self, evidence):
                    return toy_spatial()

            class OnlyCount:
                def predict_count(self, evidence, query):
                    return 2

                def predict_exist(self, evidence, query):
                    return True

            cluster2 = CompositeCapabilityProvider(
                OnlyColor(), OnlyShape(), OnlySpatial(), OnlyCount(), name="cluster2"
            )
            self.assertEqual(
                ProgramExecutor(cluster2, count_source="head")
                .execute(program, toy_evidence(), qa_id="toy:count")
                .answer,
                "2",
            )


    def _native_dump_rows(self):
        """模拟 train-core evaluate_capability --dump-predictions 的逐样本行。"""
        rows = []
        for i in range(5):
            color_probs = [
                1.0 if c == COLOR_LABELS[i] else 0.0
                for c in ("gray", "red", "blue", "green", "brown", "purple", "cyan", "yellow")
            ]
            shape_probs = [
                1.0 if s == SHAPE_LABELS[i] else 0.0 for s in ("cube", "sphere", "cylinder")
            ]
            rows.append({
                "capability": "color",
                "meta": {"partition": "val-dev", "image_index": 0, "object_index": i,
                         "image_filename": "toy.png"},
                "target": COLOR_LABELS[i], "prediction": COLOR_LABELS[i], "probs": color_probs,
            })
            rows.append({
                "capability": "shape",
                "meta": {"partition": "val-dev", "image_index": 0, "object_index": i,
                         "image_filename": "toy.png"},
                "target": SHAPE_LABELS[i], "prediction": SHAPE_LABELS[i], "probs": shape_probs,
            })
        for i in range(5):
            for j in range(5):
                if i == j:
                    continue
                bits = list(toy_spatial()[i][j])
                rows.append({
                    "capability": "spatial",
                    "meta": {"partition": "val-dev", "image_index": 0,
                             "reference_index": i, "target_index": j},
                    "target": bits, "prediction": bits,
                    "probs": [1.0 if b else 0.0 for b in bits],
                })
        return rows

    def test_convert_native_dump_rows_to_provider(self):
        rows = self._native_dump_rows()
        # 只添加纯 count 题；计数比较题在 native_count dump 中不存在
        count_program = [
            node("scene", (), ()),
            node("filter_color", (0,), ("red",)),
            node("count", (1,), ()),
        ]
        rows.append({
            "capability": "count", "answer_type": "count",
            "meta": {"partition": "val-dev", "id": "toy:count", "image_index": 0},
            "program": count_program, "target": 2, "prediction": 2,
            "count_probs": [0.0, 0.0, 1.0] + [0.0] * 8,
            "exist_probs": [1.0, 0.0],
        })
        images, queries = predictions_from_native_rows(rows, num_objects_by_image={0: 5})
        self.assertEqual(tuple(images[0].color), COLOR_LABELS)
        self.assertEqual(tuple(images[0].shape), SHAPE_LABELS)
        self.assertEqual(
            tuple(tuple(tuple(bits) for bits in row) for row in images[0].spatial),
            toy_spatial(),
        )
        self.assertEqual(queries["toy:count"].counts, {2: 2})
        provider = PredictionTableProvider(images, queries, name="converted")
        result = ProgramExecutor(provider, count_source="head").execute(
            count_program, toy_evidence(), qa_id="toy:count"
        )
        self.assertEqual(result.answer, "2")

        # 写文件后重载 + 胶水执行
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            dump_path = directory / "dump_count.jsonl"
            with open(dump_path, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            img_out = directory / "image_predictions.jsonl"
            qry_out = directory / "query_predictions.jsonl"
            summary = convert_native_prediction_dumps(
                [dump_path],
                image_predictions_out=img_out,
                query_predictions_out=qry_out,
                num_objects_by_image={0: 5},
            )
            self.assertEqual(summary["n_dump_rows"], len(rows))
            self.assertEqual(summary["n_images"], 1)
            self.assertEqual(summary["n_queries"], 1)
            self.assertEqual(summary["images_with_color"], 1)
            self.assertEqual(summary["images_with_shape"], 1)
            self.assertEqual(summary["images_with_spatial"], 1)
            self.assertEqual(summary["query_count_nodes"], 1)
            from adtl.e5.adapters import load_image_predictions, load_query_predictions

            self.assertEqual(load_image_predictions(img_out)[0].color, COLOR_LABELS)
            self.assertEqual(load_query_predictions(qry_out)["toy:count"].counts, {2: 2})
            provider2 = build_expert_provider(img_out, qry_out, name="converted")
            self.assertEqual(
                ProgramExecutor(provider2, count_source="head")
                .execute(count_program, toy_evidence(), qa_id="toy:count")
                .answer,
                "2",
            )

    def test_convert_native_dump_partial_spatial_and_missing_comparison(self):
        rows = self._native_dump_rows()
        # 去掉一个空间有序对的行 → 该图像不能组成完整 [N,N,4]，spatial 应为 None
        partial = [r for r in rows if not (
            r.get("capability") == "spatial"
            and r["meta"]["reference_index"] == 0
            and r["meta"]["target_index"] == 1
        )]
        images, queries = predictions_from_native_rows(partial, num_objects_by_image={0: 5})
        self.assertEqual(tuple(images[0].color), COLOR_LABELS)
        self.assertIsNone(images[0].spatial)
        provider = PredictionTableProvider(images, queries, name="partial")
        relate_program = [
            node("scene", (), ()),
            node("filter_shape", (0,), ("cylinder",)),
            node("unique", (1,), ()),
            node("relate", (2,), ("left",)),
            node("filter_shape", (3,), ("sphere",)),
            node("query_shape", (4,), ()),
        ]
        with self.assertRaises(ExecutionError) as ctx:
            ProgramExecutor(provider, count_source="set").execute(
                relate_program, toy_evidence(), qa_id="toy:relate"
            )
        self.assertEqual(ctx.exception.category, "capability_missing")

        # 计数比较题：dump 中没有该 QA 的 count 预测 → missing_prediction（不用 GT 补）
        cmp_program = [
            node("scene", (), ()),
            node("filter_color", (0,), ("red",)),
            node("count", (1,), ()),
            node("scene", (), ()),
            node("filter_shape", (3,), ("cylinder",)),
            node("count", (4,), ()),
            node("greater_than", (2, 5), ()),
        ]
        raw_rows = self._native_dump_rows()
        images2, queries2 = predictions_from_native_rows(raw_rows, num_objects_by_image={0: 5})
        self.assertNotIn("toy:cmp", queries2)
        provider2 = PredictionTableProvider(images2, queries2, name="native-dump")
        with self.assertRaises(ExecutionError) as ctx:
            ProgramExecutor(provider2, count_source="head").execute(
                cmp_program, toy_evidence(), qa_id="toy:cmp"
            )
        self.assertEqual(ctx.exception.category, "missing_prediction")

    def test_num_objects_by_image_from_derived(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            derived_path = directory / "derived_boxes.jsonl"
            rec = {
                "partition": "val-dev",
                "image_index": 7,
                "objects": [{"object_index": 0}, {"object_index": 1}, {"object_index": 2}],
            }
            other = {"partition": "val-test", "image_index": 8, "objects": [{"object_index": 0}]}
            with open(derived_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(rec) + "\n")
                handle.write(json.dumps(other) + "\n")
            self.assertEqual(num_objects_by_image_from_derived(derived_path), {7: 3})

    def test_run_predictions_glue_with_toy_files(self):
        """测试 prediction JSONL → derived_boxes → provider → metrics 的完整胶水路径。"""
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            derived_path = directory / "derived_boxes.jsonl"
            qa_path = directory / "qa_val_dev.jsonl"
            image_path = directory / "image_predictions.jsonl"
            query_path = directory / "query_predictions.jsonl"
            out_dir = directory / "out"
            derived_row = {
                "partition": "val-dev",
                "image_index": 0,
                "objects": [
                    {
                        "object_index": i,
                        "box": [POSITIONS[i][0] - 10, POSITIONS[i][1] - 10,
                                POSITIONS[i][0] + 10, POSITIONS[i][1] + 10],
                        "size": SIZE_LABELS[i],
                        "material": MATERIAL_LABELS[i],
                        "color": COLOR_LABELS[i],
                        "shape": SHAPE_LABELS[i],
                        "center_px": list(POSITIONS[i]),
                    }
                    for i in range(5)
                ],
            }
            qa_rows = [
                {
                    "id": "toy:count",
                    "image_index": 0,
                    "question": "How many red objects are there?",
                    "answer": "2",
                    "answer_type": "number",
                    "R": ["color", "count"],
                    "program": [
                        node("scene", (), ()),
                        node("filter_color", (0,), ("red",)),
                        node("count", (1,), ()),
                    ],
                },
                {
                    "id": "toy:color",
                    "image_index": 0,
                    "question": "What is the color of the small rubber thing?",
                    "answer": "blue",
                    "answer_type": "color",
                    "R": ["shape", "color"],
                    "program": [
                        node("scene", (), ()),
                        node("filter_size", (0,), ("small",)),
                        node("filter_material", (1,), ("rubber",)),
                        node("unique", (2,), ()),
                        node("query_color", (3,), ()),
                    ],
                },
            ]
            with open(derived_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(derived_row) + "\n")
            with open(qa_path, "w", encoding="utf-8") as handle:
                for row in qa_rows:
                    handle.write(json.dumps(row) + "\n")
            with open(image_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "image_index": 0,
                            "color": list(COLOR_LABELS),
                            "shape": list(SHAPE_LABELS),
                            "spatial": [[list(bits) for bits in row] for row in toy_spatial()],
                        }
                    )
                    + "\n"
                )
            with open(query_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"id": "toy:count", "counts": {"2": 2}}) + "\n")
            metrics, failures = run_predictions(
                qa_path,
                image_path,
                query_path,
                derived_path=derived_path,
                output_dir=out_dir,
                provider_name="toy-expert",
            )
            self.assertEqual(metrics["n_total"], 2)
            self.assertEqual(metrics["n_correct"], 2)
            self.assertEqual(metrics["exact_match"], 1.0)
            self.assertEqual(metrics["provider_kind"], "predictions")
            self.assertFalse(metrics["oracle_diagnostic"])
            self.assertEqual(failures, [])
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertTrue((out_dir / "failures.jsonl").exists())
            # set 模式（用预测标签符号计数）也应一致
            metrics_set, failures_set = run_predictions(
                qa_path,
                image_path,
                query_path,
                derived_path=derived_path,
                count_source="set",
                output_dir=None,
            )
            self.assertEqual(metrics_set["n_correct"], 2)
            self.assertEqual(failures_set, [])


class RecordHelperTests(unittest.TestCase):
    def test_evidence_from_record_does_not_expose_color_or_shape(self):
        record = {
            "image_index": 0,
            "objects": [
                {
                    "object_index": i,
                    "box": [p[0] - 10, p[1] - 10, p[0] + 10, p[1] + 10],
                    "size": SIZE_LABELS[i],
                    "material": MATERIAL_LABELS[i],
                    "color": COLOR_LABELS[i],
                    "shape": SHAPE_LABELS[i],
                    "center_px": list(p),
                }
                for i, p in enumerate(POSITIONS)
            ],
        }
        ev = evidence_from_record(record)
        self.assertEqual(ev.n_objects, 5)
        self.assertEqual(ev.sizes, SIZE_LABELS)
        self.assertEqual(ev.materials, MATERIAL_LABELS)
        self.assertFalse(hasattr(ev, "colors"))
        self.assertFalse(hasattr(ev, "shapes"))
        self.assertFalse(hasattr(ev, "spatial"))
        self.assertEqual([o["object_index"] for o in objects_by_index(record)], list(range(5)))

    def test_program_capability_summary(self):
        program = chain(
            ("scene", ()),
            ("filter_size", ("large",)),
            ("filter_color", ("red",)),
            ("unique", ()),
            ("same_size", ()),
            ("count", ()),
        )
        self.assertEqual(summarize_program_capabilities(program), ["color", "count"])


if __name__ == "__main__":
    unittest.main()
