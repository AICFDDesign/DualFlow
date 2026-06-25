"""
    Reference: 
    [1] Oommen, V., Khodakarami, S., Bora, A. et al. Learning turbulent flows with generative models for super resolution 
        and sparse flow reconstruction. Nat. Commun. 17, 3707 (2026). https://doi.org/10.1038/s41467-026-70145-4
    [2] https://github.com/vivekoommen/Gen4Turbulence/blob/main/3_flow_reconstruction/no/adv_training/model.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from model.MedicalNet.resnet import resnet10

class FeatureExtractor(nn.Module):
    def __init__(self, device, weight_path="./pretrained/resnet_10_23dataset.pth", in_channels=1, layers=[1, 2, 3]):
        # resnet_10_23dataset.pth file: 
        # https://github.com/vivekoommen/Gen4Turbulence/blob/main/3_flow_reconstruction/no/adv_training/pretrain/resnet_10_23dataset.pth
        super().__init__()
        self.layers = layers

        # Build model and replace first conv layer if needed
        self.model = resnet10(sample_input_D=64, sample_input_H=64, sample_input_W=64, num_seg_classes=2)

        # Remove final classification layer
        self.model.fc = nn.Identity()

        # Load weights
        checkpoint = torch.load(weight_path, map_location=device)
        state_dict = checkpoint['state_dict']

        # Remove 'module.' prefix if it exists
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}

        # Now load
        self.model.load_state_dict(state_dict, strict=False)

        # Freeze model
        for param in self.model.parameters():
            param.requires_grad = False

        # Manually extract stages for intermediate features
        self.feature_blocks = nn.ModuleList([
            nn.Sequential(self.model.conv1, self.model.bn1, self.model.relu),  # 0
            self.model.layer1,  # 1
            self.model.layer2,  # 2
            self.model.layer3,  # 3
        ])

    def forward(self, x):
        # x - B*nt, nf, nx, ny, nz
        B,C,X,Y,Z = x.shape
        x = x.reshape(B*C, 1, X, Y, Z)
        features = []
        for i, block in enumerate(self.feature_blocks):
            x = block(x)
            if i in self.layers:
                features.append(x)
        return features

class PerceptualLoss3D(nn.Module):
    ""
    def __init__(self, weight_path=None, device=None, layers=[1, 2, 3],
                 layer_weights=[0.1, 0.1, 1.0], criterion='l1'):
        ""
        super().__init__()

        self.feature_extractor = FeatureExtractor(
            device=device,
            weight_path=weight_path,
            layers=layers
        )
        self.feature_extractor.eval()
        self.layer_weights = layer_weights

        if criterion == 'l1':
            self.criterion = nn.L1Loss()
        elif criterion == 'l2':
            self.criterion = nn.MSELoss()
        else:
            raise ValueError(f"Unknown criterion: {criterion}")

    def forward(self, gen, imgs):
        b,c,d,h,w = imgs.shape
        imgs_folded = imgs.reshape(b * c, 1, d, h, w)
        gen_folded = gen.reshape(b * c, 1, d, h, w)
        gen_features = self.feature_extractor(gen_folded)
        real_features = self.feature_extractor(imgs_folded)
        real_features = [real_f.detach() for real_f in real_features]
        loss_perceptual  = sum(self.criterion(gen_f, real_f) * w for gen_f, real_f, w in zip(gen_features, real_features, self.layer_weights))
        return loss_perceptual


