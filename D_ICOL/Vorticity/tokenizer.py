import numpy as np
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import torch
import yaml
import model.test_vqgan as test
from dataset.dataset_llama import load_data, tokenize_dataset
from model.model_io import load_model
from model.VQGAN import VQGAN


def load_config(config_path):
    print(f"Loading configuration from {config_path}")
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    print(f"Configuration loaded successfully.")
    return config

data_folder= './dataset/tokenized_data/'
os.makedirs(data_folder, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

config = load_config('configs/llama.yaml')
sub_t = config['data'].get('sub_t', 1)
log_dir = './outputs/vqgan/vqgan_L2_code1024/'
pth_file='model_epoch_xxx.pth'

hidden_dim, codebook_size, codebook_dim = test.get_model_config(log_dir)

# Initialize model
print("Loading model...")
model = VQGAN(hidden_dim=hidden_dim, codebook_size=codebook_size, code_dim=codebook_dim).to(device)
load_model(model, os.path.join(log_dir, 'checkpoints', pth_file), device)

data, n_cases, n_time, H, W = load_data(config['data']['train_data_path'])
data_test, n_cases_test, n_time_test, H_test, W_test = load_data(config['data']['test_data_path'])
data_val, n_cases_val, n_time_val, H_val, W_val = load_data(config['data']['val_data_path'])
data_ood, n_cases_ood, n_time_ood, H_ood, W_ood = load_data(config['data']['ood_data_path'])

embedding_indices = tokenize_dataset(model, data, n_cases, n_time, H, W, batch_size=512)
embedding_indices_test = tokenize_dataset(model, data_test, n_cases_test, n_time_test, H_test, W_test, batch_size=512)
embedding_indices_val = tokenize_dataset(model, data_val, n_cases_val, n_time_val, H_val, W_val, batch_size=512)
embedding_indices_ood = tokenize_dataset(model, data_ood, n_cases_ood, n_time_ood, H_ood, W_ood, batch_size=512)

print(f"Tokenized training data shape: {embedding_indices.shape}")
print(f"Tokenized test data shape: {embedding_indices_test.shape}")
print(f"Tokenized validation data shape: {embedding_indices_val.shape}")
print(f"Tokenized OOD data shape: {embedding_indices_ood.shape}")

file_name = f"tokenized_train_data.npy"
file_name_test = f"tokenized_test_data.npy"
file_name_val = f"tokenized_val_data.npy"
file_name_ood = f"tokenized_ood_data.npy"


np.save(os.path.join(data_folder, file_name), embedding_indices)
np.save(os.path.join(data_folder, file_name_test), embedding_indices_test)
np.save(os.path.join(data_folder, file_name_val), embedding_indices_val)
np.save(os.path.join(data_folder, file_name_ood), embedding_indices_ood)
