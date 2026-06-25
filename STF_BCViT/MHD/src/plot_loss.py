import matplotlib.pyplot as plt
import re
import os

def plot_loss_curves(log_dir):
    fig_name = log_dir+"loss_curve.svg"
    if os.path.exists(fig_name):
        print(f"Loss curve already exists at {fig_name}, skipping plot.")
        return
    log_file = log_dir + 'output.log'

    loss_vqgan = []
    loss_recon = []
    loss_perce = []
    loss_embed = []
    loss_d_weight = []
    loss_gan = []
    loss_disc = []
    epochs = []
    epochs_test = []
    loss_recon_test = []
    loss_vqgan_test = []
    loss_perce_test = []
    loss_embed_test = []
    loss_disc_test = []
    #Epoch 1 train Losses: VQGAN: 0.921861, Recon: 0.874147, Embedding: 0.002589, D_Weight: 0.00, GAN: 0.000000, Disc: 0.5313, Perceptual: 0.045125
    train_pattern = re.compile(
        r'Epoch (\d+) train Losses: VQGAN: ([\d\.]+), Recon: ([\d\.]+), Embedding: ([\d\.]+), D_Weight: ([\d\.]+), GAN: ([\d\.]+), Disc: ([\d\.]+), Perceptual: ([\d\.]+)'
    )
    # Epoch 20 valid Losses: VQGAN: 0.4092, Recon: 0.4047, Embedding: 0.0045, Disc: 0.0000
    test_pattern = re.compile(
        r'Epoch (\d+) valid Losses: VQGAN: ([\d\.]+), Recon: ([\d\.]+), Embedding: ([\d\.]+), Disc: ([\d\.]+)'
    )
    m_i = 0
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            train_match = train_pattern.search(line)
            if train_match:
                m_i += 1
                epochs.append(int(train_match.group(1)))
                loss_vqgan.append(float(train_match.group(2)))
                loss_recon.append(float(train_match.group(3)))
                loss_embed.append(float(train_match.group(4)))
                loss_d_weight.append(float(train_match.group(5)))
                loss_gan.append(float(train_match.group(6)))
                loss_disc.append(float(train_match.group(7)))
                loss_perce.append(float(train_match.group(8)))
            test_match = test_pattern.search(line)
            if test_match:
                epochs_test.append(int(test_match.group(1)))
                loss_vqgan_test.append(float(test_match.group(2)))
                loss_recon_test.append(float(test_match.group(3)))
                loss_embed_test.append(float(test_match.group(4)))
                loss_disc_test.append(float(test_match.group(5)))
    print(f"Found {m_i} epochs of training logs.")
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss_vqgan, label="VQGAN Loss")
    plt.plot(epochs, loss_recon, label="Recon. Loss")
    plt.plot(epochs, loss_perce, label="Perceptual Loss")
    plt.plot(epochs, loss_embed, label="Embedding Loss")
    # plt.plot(epochs, loss_d_weight, label="D_Weight Loss")
    plt.plot(epochs, loss_gan, label="GAN Loss")
    plt.plot(epochs, loss_disc, label="Disc. Loss")
    if epochs_test:
        plt.plot(epochs_test, loss_vqgan_test, label="VQGAN Loss (Test)", linestyle='--')
        plt.plot(epochs_test, loss_recon_test, label="Recon Loss (Test)", linestyle='--')
        plt.plot(epochs_test, loss_embed_test, label="Embed. Loss (Test)", linestyle='--')
        plt.plot(epochs_test, loss_disc_test, label="Disc. Loss (Test)", linestyle='--')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(fig_name)
    print(f"Saved loss curve to {fig_name}")

def plot_loss_llama(log_dir):
    fig_name = log_dir+"loss_curve.svg"
    if os.path.exists(fig_name):
        print(f"Loss curve already exists at {fig_name}, skipping plot.")
        return
    log_file = log_dir + 'output.log'

    loss = []
    epochs = []
    loss_test = []
    epoch_test = []
    #[Epoch 500] Train Loss: 1.839749
    train_pattern = re.compile(
        r'\[Epoch (\d+)\] Train Loss: ([\d\.]+)'
    )
    test_pattern = re.compile(
        r'\[Epoch (\d+)\] Test Loss: ([\d\.]+)'
    )
    m_i = 0
    m_j = 0
    with open(log_file, "r", encoding="utf-8") as f:
        for line in f:
            train_match = train_pattern.search(line)
            test_match = test_pattern.search(line)
            if train_match:
                m_i += 1
                epochs.append(int(train_match.group(1)))
                loss.append(float(train_match.group(2)))
            if test_match:
                m_j += 1
                epoch_test.append(int(test_match.group(1)))
                loss_test.append(float(test_match.group(2)))
    print(f"Found {m_i} epochs of training logs.")
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, loss, label="train Loss")
    plt.plot(epoch_test, loss_test, label="test Loss")
    plt.xlabel("Epoch")
    plt.ylabel("NLL Loss")
    plt.yscale("log")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(fig_name)
    print(f"Saved loss curve to {fig_name}")

