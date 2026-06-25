import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# ---------------------------------------------------------

# ---------------------------------------------------------
class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, beta=0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # code book size = num_embeddings, code dim = embedding_dim
        self.beta = beta


        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

    def forward(self, z):
        # z shape: [Batch, Channel, Height, Width]

        b, c, h, w = z.shape
        z_flattened = rearrange(z, 'b c h w -> (b h w) c', b=b, h=h, w=w, c=c)


        d = torch.sum(z_flattened ** 2, dim=1, keepdim=True) +\
            torch.sum(self.embedding.weight**2, dim=1) -\
            2 * torch.matmul(z_flattened, self.embedding.weight.t())


        min_encoding_indices = torch.argmin(d, dim=1).unsqueeze(1)
        z_q = self.embedding(min_encoding_indices)

        z_q = rearrange(z_q, '(b h w) 1 c -> b c h w', b=b, h=h, w=w, c=c)




        loss = torch.mean((z_q.detach() - z) ** 2) + self.beta * torch.mean((z_q - z.detach()) ** 2)

        # Straight-Through Estimator (STE)

        z_q = z + (z_q - z).detach()

        return z_q, loss, min_encoding_indices

# ---------------------------------------------------------

# ---------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        return self.block(x) + self.shortcut(x)

class Downsample(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)
    def forward(self, x):
        pad = (0,1,0,1)
        x = F.pad(x, pad, mode="constant", value=0)
        x = self.conv(x)
        return x

class UpSampleBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.conv(x)
        return x

class AttnBlock(nn.Module):
    def __init__(self, in_channels, qk_norm=True, gate=True, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels
        self.qk_norm = qk_norm

        self.norm = nn.GroupNorm(32, in_channels)
        self.q = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.k = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.v = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.proj_out = nn.Conv2d(in_channels, in_channels, kernel_size=1, stride=1, padding=0)
        self.gate = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1, padding=0)
        self.q_norm = nn.GroupNorm(32, in_channels)
        self.k_norm = nn.GroupNorm(32, in_channels)

        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)


    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        gate_score = self.gate(h_)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # compute attention
        b,c,h,w = q.shape
        q = rearrange(q, 'b c h w -> b (h w) c')
        k = rearrange(k, 'b c h w -> b c (h w)')
        w_ = torch.bmm(q,k)
        w_ = w_ * (int(c)**(-0.5))
        w_ = F.softmax(w_, dim=2)
        w_ = self.attn_dropout(w_)

        # attend to values
        v = rearrange(v, 'b c h w -> b c (h w)')
        w_ = w_.permute(0,2,1)
        h_ = torch.bmm(v,w_)
        h_ = rearrange(h_, 'b c (h w) -> b c h w', h=h, w=w)
        h_ = h_ * torch.sigmoid(gate_score)

        h_ = self.proj_out(h_)
        h_ = self.proj_dropout(h_)

        return x+h_


# ---------------------------------------------------------

# ---------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, image_channels, hidden_dim, dropout=0.0):
        super(Encoder, self).__init__()
        channels = [128, 128, 128, 256, 256, 512]
        # channels = [128, 256, 256, 512, 512, 1024] # for 1024 code dim
        attn_resolutions = [8]
        num_res_blocks = 2 # 3 for 1024 code dim
        resolution = 128
        layers = [nn.Conv2d(image_channels, channels[0], 3, 1, 1)]
        for i in range(len(channels)-1):
            in_channels = channels[i]
            out_channels = channels[i + 1]
            for j in range(num_res_blocks):
                layers.append(ResBlock(in_channels, out_channels, dropout=dropout))
                in_channels = out_channels
                if resolution in attn_resolutions:
                    layers.append(AttnBlock(in_channels, dropout=dropout))
            if i != len(channels)-2:
                layers.append(Downsample(channels[i+1]))
                resolution //= 2
        layers.append(ResBlock(channels[-1], channels[-1], dropout=dropout))
        layers.append(AttnBlock(channels[-1], dropout=dropout))
        layers.append(ResBlock(channels[-1], channels[-1], dropout=dropout))
        layers.append(nn.GroupNorm(32, channels[-1]))
        layers.append(nn.SiLU())
        layers.append(nn.Conv2d(channels[-1], hidden_dim, 3, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# ---------------------------------------------------------

# ---------------------------------------------------------
class Decoder(nn.Module):
    def __init__(self, hidden_dim, image_channels, dropout=0.0):
        super(Decoder, self).__init__()
        channels = [512, 256, 256, 128, 128]
        # channels = [1024, 512, 512, 256, 256] # for 1024 code dim
        attn_resolutions = [8]
        num_res_blocks = 3
        resolution = 8

        in_channels = channels[0]
        layers = [nn.Conv2d(hidden_dim, in_channels, 3, 1, 1),
                  ResBlock(in_channels, in_channels, dropout=dropout),
                  AttnBlock(in_channels, dropout=dropout),
                  ResBlock(in_channels, in_channels, dropout=dropout)]

        for i in range(len(channels)):
            out_channels = channels[i]
            for j in range(num_res_blocks):
                layers.append(ResBlock(in_channels, out_channels, dropout=dropout))
                in_channels = out_channels
                if resolution in attn_resolutions:
                    layers.append(AttnBlock(in_channels, dropout=dropout))
            if i != 0:
                layers.append(UpSampleBlock(in_channels))
                resolution *= 2

        layers.append(nn.GroupNorm(32, in_channels))
        layers.append(nn.SiLU())
        layers.append(nn.Conv2d(in_channels, image_channels, 3, 1, 1))
        # layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def get_last_layer(self):
        return self.model[-1].weight

    def forward(self, x):
        return self.model(x)

# ---------------------------------------------------------

# ---------------------------------------------------------
class VQGAN(nn.Module):
    def __init__(self, img_channels=1, hidden_dim=256, codebook_size=512, code_dim=64, dropout=0.0):
        super().__init__()
        self.encoder = Encoder(img_channels, hidden_dim, dropout=dropout)
        self.pre_quant_conv = nn.Conv2d(hidden_dim, code_dim, 1)

        self.quantizer = VectorQuantizer(codebook_size, code_dim)

        self.post_quant_conv = nn.Conv2d(code_dim, hidden_dim, 1)
        self.decoder = Decoder(hidden_dim, img_channels, dropout=dropout)

    def forward(self, x):
        # 1. Encode
        z = self.encoder(x)
        z = self.pre_quant_conv(z)

        # 2. Quantize
        z_q, embedding_loss, _ = self.quantizer(z)

        # 3. Decode
        z_q_dec = self.post_quant_conv(z_q)
        x_recon = self.decoder(z_q_dec)

        return x_recon, embedding_loss

def calculate_adaptive_weight(perceptual_loss, gan_loss, last_layer):
    p_grads = torch.autograd.grad(perceptual_loss, last_layer, retain_graph=True)[0]
    g_grads = torch.autograd.grad(gan_loss, last_layer, retain_graph=True)[0]

    d_weight = torch.norm(p_grads) / (torch.norm(g_grads) + 1e-4)
    d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
    return d_weight

def adopt_weight(weight, epoch, threshold=0, value=0.0):
    if epoch < threshold-1:
        weight = value
    return weight

class RelativeL2(nn.Module):
    def forward(self, x, y):
        x = rearrange(x, "b ... -> b (...)")
        y = rearrange(y, "b ... -> b (...)")
        diff_norms = torch.linalg.norm(x - y, ord=2, dim=-1)
        y_norms = torch.linalg.norm(y, ord=2, dim=-1)
        return (diff_norms / y_norms).mean()
