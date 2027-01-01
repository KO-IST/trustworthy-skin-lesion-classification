from cnn_kan import CNN_KAN
import timm
from pipeline.utils import get_model_profile


def create_model(backbone, num_classes, pretrained=True, use_kan=False, config=None):
    # for KAN classifier
    if use_kan:
        profile = get_model_profile(backbone, config)
        return CNN_KAN(
            backbone_name=backbone,
            num_classes=num_classes,
            input_size=profile["input_size"],
            pretrained=pretrained
        )

    # normal timm model
    return timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=num_classes
    )
