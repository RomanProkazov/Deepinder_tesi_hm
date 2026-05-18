from timm import create_model

model = create_model(
    "efficientnet_b0",
    pretrained=True,
    features_only=True,
)

print(model)
print(model.feature_info)
print("Channels:", model.feature_info.channels())
print("Reductions:", model.feature_info.reduction())
