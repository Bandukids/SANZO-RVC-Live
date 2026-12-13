"""Generate a shape-only audio loopback for the test APK. No trained weights."""
from pathlib import Path
from onnx import TensorProto as T, helper as h, save, checker

spec = h.make_tensor_value_info
graph = h.make_graph(
    [h.make_node("Concat", ["wave", "wave", "wave"], ["voice"], axis=1)],
    "loopback",
    [spec("wave", T.FLOAT, [1, 16000]), spec("pitch", T.INT64, [1, 100]),
     spec("hz", T.FLOAT, [1, 100])],
    [spec("voice", T.FLOAT, [1, 48000])],
)
model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
checker.check_model(model)
out = Path(__file__).resolve().parents[1] / "app/src/androidTest/assets/signal.onnx"
out.parent.mkdir(parents=True, exist_ok=True)
save(model, out)
