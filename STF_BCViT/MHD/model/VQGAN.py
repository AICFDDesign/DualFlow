import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# ---------------------------------------------------------

# ---------------------------------------------------------
def make_group_norm(channels):
    num_groups = min(32, channels)
    while channels % num_groups != 0:
        num_groups -= 1
    return nn.GroupNorm(num_groups, channels)

def circular_conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True):
    return nn.Conv3d(
        in_channels,
        out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        padding_mode="circular",
        bias=bias,
    )

# ---------------------------------------------------------

# ---------------------------------------------------------
class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, beta=0.25, ema_decay=0.99, ema_epsilon=1e-5,
                 reset_threshold=1.0):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta
        self.ema_decay = ema_decay
        self.ema_epsilon = ema_epsilon
        self.reset_threshold = reset_threshold


        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)


        self.register_buffer('ema_cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('ema_embedding_avg', self.embedding.weight.data.clone())
        self.register_buffer('usage_count', torch.zeros(num_embeddings))

    def forward(self, z):
        # z shape: [Batch, Channel, Depth, Height, Width]
        b, c, d, h, w = z.shape
        z_flattened = rearrange(z, 'b c d h w -> (b d h w) c', b=b, d=d, h=h, w=w, c=c)


        dist = torch.sum(z_flattened ** 2, dim=1, keepdim=True) +\
            torch.sum(self.embedding.weight ** 2, dim=1) -\
            2 * torch.matmul(z_flattened, self.embedding.weight.t())


        min_encoding_indices = torch.argmin(dist, dim=1)
        z_q = self.embedding(min_encoding_indices)


        if self.training:

            encodings = F.one_hot(min_encoding_indices, self.num_embeddings).float()  # (N, K)


            batch_cluster_size = encodings.sum(0)  # (K,)
            self.ema_cluster_size.data.mul_(self.ema_decay).add_(
                batch_cluster_size, alpha=1 - self.ema_decay
            )


            batch_embedding_sum = encodings.t() @ z_flattened.detach()  # (K, D)
            self.ema_embedding_avg.data.mul_(self.ema_decay).add_(
                batch_embedding_sum, alpha=1 - self.ema_decay
            )

            # Laplacian smoothing on cluster size
            n = self.ema_cluster_size.sum()
            cluster_size_smoothed = (
                (self.ema_cluster_size + self.ema_epsilon) /
                (n + self.num_embeddings * self.ema_epsilon) * n
            )


            self.embedding.weight.data.copy_(
                self.ema_embedding_avg / cluster_size_smoothed.unsqueeze(1)
            )


            self.usage_count.data.add_(batch_cluster_size)



            dead_codes = (self.ema_cluster_size < self.reset_threshold)
            n_dead = dead_codes.sum().item()
            if n_dead > 0:

                n_samples = z_flattened.shape[0]
                random_indices = torch.randint(0, n_samples, (n_dead,), device=z.device)
                random_vectors = z_flattened.detach()[random_indices]

                self.embedding.weight.data[dead_codes] = random_vectors
                self.ema_embedding_avg.data[dead_codes] = random_vectors
                self.ema_cluster_size.data[dead_codes] = self.reset_threshold


        z_q = z_q.view(b, d, h, w, c).permute(0, 4, 1, 2, 3).contiguous()


        loss = self.beta * torch.mean((z_q.detach() - z) ** 2)

        # Straight-Through Estimator (STE)
        z_q = z + (z_q - z).detach()

        return z_q, loss, min_encoding_indices

    def get_codebook_utilization(self):
        ""
        total = self.usage_count.sum().item()
        if total == 0:
            return 0.0, 0
        active = (self.usage_count > 0).sum().item()
        utilization = active / self.num_embeddings
        return utilization, active

    def reset_usage_count(self):
        ""
        self.usage_count.zero_()

# ---------------------------------------------------------

# ---------------------------------------------------------
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            make_group_norm(in_channels),
            nn.SiLU(),
            circular_conv3d(in_channels, out_channels, 3, padding=1),
            make_group_norm(out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            circular_conv3d(out_channels, out_channels, 3, padding=1),
        )
        if in_channels != out_channels:
            self.shortcut = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        return self.block(x) + self.shortcut(x)

class Downsample(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=2, padding=0)
    def forward(self, x):

        pad = (0, 1, 0, 1, 0, 1)
        x = F.pad(x, pad, mode="circular")
        x = self.conv(x)
        return x

class UpSampleBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = circular_conv3d(in_channels, in_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.conv(x)
        return x

class AttnBlock(nn.Module):
    def __init__(self, in_channels, qk_norm=True, gate=True, dropout=0.0):
        super().__init__()
        self.in_channels = in_channels

        self.norm = make_group_norm(in_channels)
        self.q = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.k = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.v = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.proj_out = nn.Conv3d(in_channels, in_channels, kernel_size=1)
        self.gate = nn.Conv3d(in_channels, 1, kernel_size=1)

        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = make_group_norm(in_channels)
            self.k_norm = make_group_norm(in_channels)

        self.attn_dropout = dropout
        self.proj_dropout = nn.Dropout(dropout)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)
        gate_score = self.gate(h_)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Reshape for attention: (b, c, d, h, w) -> (b, d*h*w, c)
        b, c, d, h, w = q.shape
        q = rearrange(q, 'b c d h w -> b (d h w) c')
        k = rearrange(k, 'b c d h w -> b (d h w) c')
        v = rearrange(v, 'b c d h w -> b (d h w) c')

        # Use PyTorch's optimized scaled_dot_product_attention
        # This automatically uses Flash Attention if available
        h_ = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=False
        )

        # Reshape back: (b, d*h*w, c) -> (b, c, d, h, w)
        h_ = rearrange(h_, 'b (d h w) c -> b c d h w', d=d, h=h, w=w)
        h_ = h_ * torch.sigmoid(gate_score)

        h_ = self.proj_out(h_)
        h_ = self.proj_dropout(h_)

        return x + h_



# ---------------------------------------------------------


# ---------------------------------------------------------
class Encoder(nn.Module):
    def __init__(self, image_channels, hidden_dim, dropout=0.0):
        super(Encoder, self).__init__()
        channels = [ 32, 64, 128, 256, 512]
        attn_resolutions = [4]
        num_res_blocks = 2
        resolution = 32
        layers = [circular_conv3d(image_channels, channels[0], 3, 1, 1)]
        for i in range(len(channels)-1):
            in_channels = channels[i]
            out_channels = channels[i + 1]
            for j in range(num_res_blocks):
                layers.append(ResBlock(in_channels, out_channels, dropout=dropout))
                in_channels = out_channels
            if i < 2:
                layers.append(Downsample(channels[i+1]))
                resolution //= 2
        layers.append(ResBlock(channels[-1], channels[-1], dropout=dropout))
        layers.append(ResBlock(channels[-1], channels[-1], dropout=dropout))
        layers.append(make_group_norm(channels[-1]))
        layers.append(nn.SiLU())
        layers.append(circular_conv3d(channels[-1], hidden_dim, 3, 1, 1))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# ---------------------------------------------------------


# ---------------------------------------------------------
class Decoder(nn.Module):
    def __init__(self, hidden_dim, image_channels, dropout=0.0):
        super(Decoder, self).__init__()
        channels = [512, 256, 128, 64]
        attn_resolutions = [8]
        num_res_blocks = 2
        resolution = 8

        in_channels = channels[0]
        layers = [circular_conv3d(hidden_dim, in_channels, 3, 1, 1),
                  ResBlock(in_channels, in_channels, dropout=dropout),
                #   AttnBlock(in_channels, dropout=dropout),
                  ResBlock(in_channels, in_channels, dropout=dropout)]

        for i in range(len(channels)):
            out_channels = channels[i]
            for j in range(num_res_blocks):
                layers.append(ResBlock(in_channels, out_channels, dropout=dropout))
                in_channels = out_channels
            if i < 2:
                layers.append(UpSampleBlock(in_channels))
                resolution *= 2

        layers.append(make_group_norm(in_channels))
        layers.append(nn.SiLU())
        layers.append(circular_conv3d(in_channels, image_channels, 3, 1, 1))
        self.model = nn.Sequential(*layers)

    def get_last_layer(self):
        return self.model[-1].weight

    def forward(self, x):
        return self.model(x)

# ---------------------------------------------------------

# ---------------------------------------------------------
class VQGAN(nn.Module):
    def __init__(self, img_channels=7, hidden_dim=128, codebook_size=1024, code_dim=32, dropout=0.0):
        super().__init__()
        self.encoder = Encoder(img_channels, hidden_dim, dropout=dropout)
        self.pre_quant_conv = nn.Conv3d(hidden_dim, code_dim, 1)

        self.quantizer = VectorQuantizer(codebook_size, code_dim)

        self.post_quant_conv = nn.Conv3d(code_dim, hidden_dim, 1)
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
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        x = rearrange(x, "b ... -> b (...)")
        y = rearrange(y, "b ... -> b (...)")
        diff_norms = torch.linalg.norm(x - y, ord=2, dim=-1)
        y_norms = torch.linalg.norm(y, ord=2, dim=-1)
        return (diff_norms / y_norms).mean()
