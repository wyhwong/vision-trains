import enum


class TaskType(enum.StrEnum):
    """The machine learning task type."""

    CLASSIFICATION = "classification"
    DETECTION = "detection"


class OptimizerType(enum.StrEnum):
    """The optimizer type."""

    SGD = "sgd"
    RMSPROP = "rmsprop"
    ADAM = "adam"
    ADAMW = "adamw"


class SchedulerType(enum.StrEnum):
    """The scheduler type."""

    STEP = "step"
    COSINE = "cosine"


class Criterion(enum.StrEnum):
    """The best model selection criteria."""

    LOSS = "loss"
    ACCURACY = "accuracy"
    F1 = "f1"
    MAP = "map"


class LossType(enum.StrEnum):
    """Supported classification loss functions."""

    CROSS_ENTROPY = "cross_entropy"
    FOCAL = "focal"


class ExportFormat(enum.StrEnum):
    """Supported model export formats."""

    ONNX = "onnx"
    TORCH_EXPORT = "torch_export"
    QUANTIZED_DYNAMIC = "quantized_dynamic"


class InterpolationType(enum.StrEnum):
    """The interpolation type.
    These are based on the support of torchvision.
    Details please check:
    https://pytorch.org/vision/stable/generated/torchvision.transforms.functional.resize.html
    """

    NEAREST = "nearest"
    NEAREST_EXACT = "nearest_exact"
    BILINEAR = "bilinear"
    BICUBIC = "bicubic"


class PaddingType(enum.StrEnum):
    """The padding type."""

    TOPLEFT = "top_left"
    TOPRIGHT = "top_right"
    BOTTOMLEFT = "bottom_left"
    BOTTOMRIGHT = "bottom_right"
    CENTER = "center"


class ModelBackbone(enum.StrEnum):
    """Supported TorchVision classification (80) and object detection (9) backbones."""

    # ResNet / ResNeXt / Wide ResNet
    RESNET18 = "resnet18"
    RESNET34 = "resnet34"
    RESNET50 = "resnet50"
    RESNET101 = "resnet101"
    RESNET152 = "resnet152"
    RESNEXT50_32X4D = "resnext50_32x4d"
    RESNEXT101_32X8D = "resnext101_32x8d"
    RESNEXT101_64X4D = "resnext101_64x4d"
    WIDE_RESNET50_2 = "wide_resnet50_2"
    WIDE_RESNET101_2 = "wide_resnet101_2"

    # AlexNet & VGG
    ALEXNET = "alexnet"
    VGG11 = "vgg11"
    VGG11_BN = "vgg11_bn"
    VGG13 = "vgg13"
    VGG13_BN = "vgg13_bn"
    VGG16 = "vgg16"
    VGG16_BN = "vgg16_bn"
    VGG19 = "vgg19"
    VGG19_BN = "vgg19_bn"

    # SqueezeNet & DenseNet & Inception & GoogLeNet
    SQUEEZENET1_0 = "squeezenet1_0"
    SQUEEZENET1_1 = "squeezenet1_1"
    DENSENET121 = "densenet121"
    DENSENET161 = "densenet161"
    DENSENET169 = "densenet169"
    DENSENET201 = "densenet201"
    INCEPTION_V3 = "inception_v3"
    GOOGLENET = "googlenet"

    # ConvNeXt
    CONVNEXT_TINY = "convnext_tiny"
    CONVNEXT_SMALL = "convnext_small"
    CONVNEXT_BASE = "convnext_base"
    CONVNEXT_LARGE = "convnext_large"

    # EfficientNet & EfficientNetV2
    EFFICIENTNET_B0 = "efficientnet_b0"
    EFFICIENTNET_B1 = "efficientnet_b1"
    EFFICIENTNET_B2 = "efficientnet_b2"
    EFFICIENTNET_B3 = "efficientnet_b3"
    EFFICIENTNET_B4 = "efficientnet_b4"
    EFFICIENTNET_B5 = "efficientnet_b5"
    EFFICIENTNET_B6 = "efficientnet_b6"
    EFFICIENTNET_B7 = "efficientnet_b7"
    EFFICIENTNET_V2_S = "efficientnet_v2_s"
    EFFICIENTNET_V2_M = "efficientnet_v2_m"
    EFFICIENTNET_V2_L = "efficientnet_v2_l"

    # MobileNetV2 & MobileNetV3 & MNASNet & ShuffleNetV2
    MOBILENET_V2 = "mobilenet_v2"
    MOBILENET_V3_SMALL = "mobilenet_v3_small"
    MOBILENET_V3_LARGE = "mobilenet_v3_large"
    MNASNET0_5 = "mnasnet0_5"
    MNASNET0_75 = "mnasnet0_75"
    MNASNET1_0 = "mnasnet1_0"
    MNASNET1_3 = "mnasnet1_3"
    SHUFFLENET_V2_X0_5 = "shufflenet_v2_x0_5"
    SHUFFLENET_V2_X1_0 = "shufflenet_v2_x1_0"
    SHUFFLENET_V2_X1_5 = "shufflenet_v2_x1_5"
    SHUFFLENET_V2_X2_0 = "shufflenet_v2_x2_0"

    # Vision Transformer (ViT), Swin / SwinV2, MaxViT
    VIT_B_16 = "vit_b_16"
    VIT_B_32 = "vit_b_32"
    VIT_L_16 = "vit_l_16"
    VIT_L_32 = "vit_l_32"
    VIT_H_14 = "vit_h_14"
    SWIN_T = "swin_t"
    SWIN_S = "swin_s"
    SWIN_B = "swin_b"
    SWIN_V2_T = "swin_v2_t"
    SWIN_V2_S = "swin_v2_s"
    SWIN_V2_B = "swin_v2_b"
    MAXVIT_T = "maxvit_t"

    # RegNet X & Y
    REGNET_X_400MF = "regnet_x_400mf"
    REGNET_X_800MF = "regnet_x_800mf"
    REGNET_X_1_6GF = "regnet_x_1_6gf"
    REGNET_X_3_2GF = "regnet_x_3_2gf"
    REGNET_X_8GF = "regnet_x_8gf"
    REGNET_X_16GF = "regnet_x_16gf"
    REGNET_X_32GF = "regnet_x_32gf"
    REGNET_Y_400MF = "regnet_y_400mf"
    REGNET_Y_800MF = "regnet_y_800mf"
    REGNET_Y_1_6GF = "regnet_y_1_6gf"
    REGNET_Y_3_2GF = "regnet_y_3_2gf"
    REGNET_Y_8GF = "regnet_y_8gf"
    REGNET_Y_16GF = "regnet_y_16gf"
    REGNET_Y_32GF = "regnet_y_32gf"
    REGNET_Y_128GF = "regnet_y_128gf"

    # Object Detection backbones
    FASTERRCNN_RESNET50_FPN = "fasterrcnn_resnet50_fpn"
    FASTERRCNN_RESNET50_FPN_V2 = "fasterrcnn_resnet50_fpn_v2"
    FASTERRCNN_MOBILENET_V3_LARGE_FPN = "fasterrcnn_mobilenet_v3_large_fpn"
    FASTERRCNN_MOBILENET_V3_LARGE_320_FPN = "fasterrcnn_mobilenet_v3_large_320_fpn"
    FCOS_RESNET50_FPN = "fcos_resnet50_fpn"
    RETINANET_RESNET50_FPN = "retinanet_resnet50_fpn"
    RETINANET_RESNET50_FPN_V2 = "retinanet_resnet50_fpn_v2"
    SSD300_VGG16 = "ssd300_vgg16"
    SSDLITE320_MOBILENET_V3_LARGE = "ssdlite320_mobilenet_v3_large"

    @classmethod
    def resnets(cls) -> list["ModelBackbone"]:
        """Return ResNet, ResNeXt, and Wide ResNet backbones."""

        return [
            cls.RESNET18,
            cls.RESNET34,
            cls.RESNET50,
            cls.RESNET101,
            cls.RESNET152,
            cls.RESNEXT50_32X4D,
            cls.RESNEXT101_32X8D,
            cls.RESNEXT101_64X4D,
            cls.WIDE_RESNET50_2,
            cls.WIDE_RESNET101_2,
        ]

    @property
    def is_resnet(self) -> bool:
        """Check if the backbone is a ResNet family model."""

        return self in self.resnets()

    @classmethod
    def alexnets(cls) -> list["ModelBackbone"]:
        """Return AlexNet backbones."""

        return [cls.ALEXNET]

    @property
    def is_alexnet(self) -> bool:
        """Check if the backbone is AlexNet."""

        return self in self.alexnets()

    @classmethod
    def vggs(cls) -> list["ModelBackbone"]:
        """Return VGG backbones."""

        return [cls.VGG11, cls.VGG11_BN, cls.VGG13, cls.VGG13_BN, cls.VGG16, cls.VGG16_BN, cls.VGG19, cls.VGG19_BN]

    @property
    def is_vgg(self) -> bool:
        """Check if the backbone is VGG."""

        return self in self.vggs()

    @classmethod
    def squeezenets(cls) -> list["ModelBackbone"]:
        """Return SqueezeNet backbones."""

        return [cls.SQUEEZENET1_0, cls.SQUEEZENET1_1]

    @property
    def is_squeezenet(self) -> bool:
        """Check if the backbone is SqueezeNet."""

        return self in self.squeezenets()

    @classmethod
    def densenets(cls) -> list["ModelBackbone"]:
        """Return DenseNet backbones."""

        return [cls.DENSENET121, cls.DENSENET161, cls.DENSENET169, cls.DENSENET201]

    @property
    def is_densenet(self) -> bool:
        """Check if the backbone is DenseNet."""

        return self in self.densenets()

    @classmethod
    def inceptionnets(cls) -> list["ModelBackbone"]:
        """Return Inception backbones."""

        return [cls.INCEPTION_V3]

    @property
    def is_inception(self) -> bool:
        """Check if the backbone is Inception."""

        return self in self.inceptionnets()

    @classmethod
    def googlenets(cls) -> list["ModelBackbone"]:
        """Return GoogLeNet backbones."""

        return [cls.GOOGLENET]

    @property
    def is_googlenet(self) -> bool:
        """Check if the backbone is GoogLeNet."""

        return self in self.googlenets()

    @classmethod
    def convnexts(cls) -> list["ModelBackbone"]:
        """Return ConvNeXt backbones."""

        return [cls.CONVNEXT_TINY, cls.CONVNEXT_SMALL, cls.CONVNEXT_BASE, cls.CONVNEXT_LARGE]

    @property
    def is_convnext(self) -> bool:
        """Check if the backbone is ConvNeXt."""

        return self in self.convnexts()

    @classmethod
    def efficientnets(cls) -> list["ModelBackbone"]:
        """Return EfficientNet and EfficientNetV2 backbones."""

        return [
            cls.EFFICIENTNET_B0,
            cls.EFFICIENTNET_B1,
            cls.EFFICIENTNET_B2,
            cls.EFFICIENTNET_B3,
            cls.EFFICIENTNET_B4,
            cls.EFFICIENTNET_B5,
            cls.EFFICIENTNET_B6,
            cls.EFFICIENTNET_B7,
            cls.EFFICIENTNET_V2_S,
            cls.EFFICIENTNET_V2_M,
            cls.EFFICIENTNET_V2_L,
        ]

    @property
    def is_efficientnet(self) -> bool:
        """Check if the backbone is EfficientNet or EfficientNetV2."""

        return self in self.efficientnets()

    @classmethod
    def mobilenets(cls) -> list["ModelBackbone"]:
        """Return MobileNetV2 and MobileNetV3 backbones."""

        return [cls.MOBILENET_V2, cls.MOBILENET_V3_SMALL, cls.MOBILENET_V3_LARGE]

    @property
    def is_mobilenet(self) -> bool:
        """Check if the backbone is MobileNet."""

        return self in self.mobilenets()

    @classmethod
    def mnasnets(cls) -> list["ModelBackbone"]:
        """Return MNASNet backbones."""

        return [cls.MNASNET0_5, cls.MNASNET0_75, cls.MNASNET1_0, cls.MNASNET1_3]

    @property
    def is_mnasnet(self) -> bool:
        """Check if the backbone is MNASNet."""

        return self in self.mnasnets()

    @classmethod
    def shufflenets(cls) -> list["ModelBackbone"]:
        """Return ShuffleNetV2 backbones."""

        return [
            cls.SHUFFLENET_V2_X0_5,
            cls.SHUFFLENET_V2_X1_0,
            cls.SHUFFLENET_V2_X1_5,
            cls.SHUFFLENET_V2_X2_0,
        ]

    @property
    def is_shufflenet(self) -> bool:
        """Check if the backbone is ShuffleNetV2."""

        return self in self.shufflenets()

    @classmethod
    def vits(cls) -> list["ModelBackbone"]:
        """Return Vision Transformer (ViT) backbones."""

        return [cls.VIT_B_16, cls.VIT_B_32, cls.VIT_L_16, cls.VIT_L_32, cls.VIT_H_14]

    @property
    def is_vit(self) -> bool:
        """Check if the backbone is Vision Transformer (ViT)."""

        return self in self.vits()

    @classmethod
    def swins(cls) -> list["ModelBackbone"]:
        """Return Swin Transformer and SwinV2 backbones."""

        return [cls.SWIN_T, cls.SWIN_S, cls.SWIN_B, cls.SWIN_V2_T, cls.SWIN_V2_S, cls.SWIN_V2_B]

    @property
    def is_swin(self) -> bool:
        """Check if the backbone is Swin Transformer."""

        return self in self.swins()

    @classmethod
    def maxvits(cls) -> list["ModelBackbone"]:
        """Return MaxViT backbones."""

        return [cls.MAXVIT_T]

    @property
    def is_maxvit(self) -> bool:
        """Check if the backbone is MaxViT."""

        return self in self.maxvits()

    @classmethod
    def regnets(cls) -> list["ModelBackbone"]:
        """Return RegNet X and Y backbones."""

        return [
            cls.REGNET_X_400MF,
            cls.REGNET_X_800MF,
            cls.REGNET_X_1_6GF,
            cls.REGNET_X_3_2GF,
            cls.REGNET_X_8GF,
            cls.REGNET_X_16GF,
            cls.REGNET_X_32GF,
            cls.REGNET_Y_400MF,
            cls.REGNET_Y_800MF,
            cls.REGNET_Y_1_6GF,
            cls.REGNET_Y_3_2GF,
            cls.REGNET_Y_8GF,
            cls.REGNET_Y_16GF,
            cls.REGNET_Y_32GF,
            cls.REGNET_Y_128GF,
        ]

    @property
    def is_regnet(self) -> bool:
        """Check if the backbone is RegNet."""

        return self in self.regnets()

    @classmethod
    def fasterrcnns(cls) -> list["ModelBackbone"]:
        """Return Faster R-CNN backbones."""

        return [
            cls.FASTERRCNN_RESNET50_FPN,
            cls.FASTERRCNN_RESNET50_FPN_V2,
            cls.FASTERRCNN_MOBILENET_V3_LARGE_FPN,
            cls.FASTERRCNN_MOBILENET_V3_LARGE_320_FPN,
        ]

    @property
    def is_fasterrcnn(self) -> bool:
        """Check if the backbone is Faster R-CNN."""

        return self in self.fasterrcnns()

    @classmethod
    def fcos_models(cls) -> list["ModelBackbone"]:
        """Return FCOS backbones."""

        return [cls.FCOS_RESNET50_FPN]

    @property
    def is_fcos(self) -> bool:
        """Check if the backbone is FCOS."""

        return self in self.fcos_models()

    @classmethod
    def retinanets(cls) -> list["ModelBackbone"]:
        """Return RetinaNet backbones."""

        return [cls.RETINANET_RESNET50_FPN, cls.RETINANET_RESNET50_FPN_V2]

    @property
    def is_retinanet(self) -> bool:
        """Check if the backbone is RetinaNet."""

        return self in self.retinanets()

    @classmethod
    def ssds(cls) -> list["ModelBackbone"]:
        """Return SSD backbones."""

        return [cls.SSD300_VGG16]

    @property
    def is_ssd(self) -> bool:
        """Check if the backbone is SSD."""

        return self in self.ssds()

    @classmethod
    def ssdlites(cls) -> list["ModelBackbone"]:
        """Return SSDLite backbones."""

        return [cls.SSDLITE320_MOBILENET_V3_LARGE]

    @property
    def is_ssdlite(self) -> bool:
        """Check if the backbone is SSDLite."""

        return self in self.ssdlites()

    @classmethod
    def classifiers(cls) -> list["ModelBackbone"]:
        """Return all classification backbones."""

        return (
            cls.resnets()
            + cls.alexnets()
            + cls.vggs()
            + cls.squeezenets()
            + cls.densenets()
            + cls.inceptionnets()
            + cls.googlenets()
            + cls.convnexts()
            + cls.efficientnets()
            + cls.mobilenets()
            + cls.mnasnets()
            + cls.shufflenets()
            + cls.vits()
            + cls.swins()
            + cls.maxvits()
            + cls.regnets()
        )

    @property
    def is_classifier(self) -> bool:
        """Check if the backbone is a classification model."""

        return self in self.classifiers()

    @classmethod
    def detectors(cls) -> list["ModelBackbone"]:
        """Return all object detection backbones."""

        return cls.fasterrcnns() + cls.fcos_models() + cls.retinanets() + cls.ssds() + cls.ssdlites()

    @property
    def is_detector(self) -> bool:
        """Check if the backbone is an object detection model."""

        return self in self.detectors()


class Phase(enum.StrEnum):
    """The execution phase."""

    TRAINING = "train"
    VALIDATION = "val"
    TESTING = "test"

    def __call__(self, suffix: str) -> str:
        """Return the phase with the suffix."""

        return f"{self.value}_{suffix}"


class FilterType(enum.StrEnum):
    """Real-time frame filters available in the deployment browser."""

    GRAYSCALE = "grayscale"
    GAUSSIAN_BLUR = "gaussian_blur"
    EDGE_DETECTION = "edge_detection"
    SHARPEN = "sharpen"
    INVERT = "invert"
    SEPIA = "sepia"
    CLAHE = "clahe"
    MIRROR = "mirror"
