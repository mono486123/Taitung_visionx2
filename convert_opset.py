import onnx
model = onnx.load("yolo11n.onnx")
for import_proto in model.opset_import:
    if import_proto.domain == "" or import_proto.domain == "ai.onnx":
        print(f"目前的 Opset 版本為: {import_proto.version}")
        import_proto.version = 19
        print("已成功修改為 Opset 19")
onnx.save(model, "yolo11n.onnx")
print("模型已成功轉換並覆蓋！")
