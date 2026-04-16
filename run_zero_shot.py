import torchvision
torchvision.disable_beta_transforms_warning()

import argparse
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from tqdm import tqdm
import time
import random
import numpy as np
import os
import logging
import seaborn as sns
import matplotlib.pyplot as plt

from model import MGSAA
from data_provider.data_factory import data_provider
from utils.tools import EarlyStopping, adjust_learning_rate, vali

os.environ['CURL_CA_BUNDLE'] = '' 
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:64" 

def makeup_logging(logging_file_nm):
    log_dir = "log"  
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, logging_file_nm)  
    logger = logging.getLogger('MGSAA_Training')
    logger.setLevel(logging.DEBUG)  
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.DEBUG)  
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)  
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

def parse_args():
    parser = argparse.ArgumentParser(description='MGSAA')
    # basic config
    parser.add_argument('--task_name', type=str, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast]')
    parser.add_argument('--is_training', type=int, default=0, help='status')
    parser.add_argument('--model', type=str, default='MGSAA', help='model name')
    parser.add_argument('--seed', type=int, default=2021, help='random seed')
    parser.add_argument('--gpt2_path', type=str, default="/home/ssm/gpt2", help='root path of gpt2')
    parser.add_argument('--device', type=str, default='cuda:0', help='device')
    parser.add_argument('--model_comment', type=str, default='21566', help='prefix when saving test results')

    # data loader
    parser.add_argument('--data', type=str, default='ETTh1', help='datasets type')
    parser.add_argument('--root_path', type=str, default="datasets/ETT-small", help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; '
                             'M:multivariate predict multivariate, S: univariate predict univariate, '
                             'MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, '
                             'options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly]')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')   
    parser.add_argument('--label_len', type=int, default=0, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')

    # model define
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--cluster_num', type=int, default=32, help='number of clusters')
    parser.add_argument('--d_model', type=int, default=128, help='dimension of Transformer Encoder ')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads of TSCluster and TSAligner')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_ff', type=int, default=32, help='dimension of nf')
    parser.add_argument('--topk', type=int, default=50, help='topk tokens for each hidden state')
    parser.add_argument('--dropout', type=float, default=0.1, help='FlattenHead dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in encoder')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--llm_model', type=str, default='GPT2', help='LLM model')
    parser.add_argument('--llm_dim', type=int, default='768', help='LLM model dimension')
    
    # optimization
    parser.add_argument('--num_workers', type=int, default=4, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=50, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=10, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='optimizer learning rate')
    parser.add_argument('--task_loss', type=str, default='l1', help='loss function,''options: l1, smooth_l1, mse')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--lr_decay', type=float, default=0.7, help='learning rate decay')
    parser.add_argument('--cos', type=int, default=0, help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    parser.add_argument('--llm_layers', type=int, default=6)
    parser.add_argument('--percent', type=int, default=100)

    # zero shot
    parser.add_argument('--zero_shot', type=int, default=1, help='1 for training zero shot')
    parser.add_argument('--target_data', type=str, default="ETTh2", help='target data for zero shot')
    
    return parser.parse_args()

def main():
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    if args.is_training:
        for ii in range(args.itr):
            setting = '{}_{}_ft{}_sl{}_pl{}_tl{}_clus{}_lr{}_lradj{}_cos{}_bs{}_pct{}_lrd{}_cmt{}'.format(
                args.task_name, args.data, args.features, args.seq_len, args.pred_len, args.task_loss, args.cluster_num, args.learning_rate, args.lradj, args.cos, args.batch_size, args.percent, args.lr_decay, args.model_comment)
            print(setting)
            logger = makeup_logging(setting)

            train_data, train_loader = data_provider(args, 'train')
            vali_data, vali_loader = data_provider(args, 'val')
            test_data, test_loader = data_provider(args, 'test')

            model = MGSAA.Model(args).float()
            model = model.to(device)  

            check_path = os.path.join(args.checkpoints, setting)
            if not os.path.exists(check_path):
                os.makedirs(check_path)

            early_stopping = EarlyStopping(patience=args.patience)  
            trained_parameters = [p for p in model.parameters() if p.requires_grad]
            model_optim = optim.Adam(trained_parameters, lr=args.learning_rate)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=10, eta_min=1e-7)

            mse_metric = nn.MSELoss()
            mae_metric = nn.L1Loss()
            smooth_l1_metric = nn.SmoothL1Loss()

            for epoch in range(args.train_epochs):
                iter_count = 0
                train_loss = 0.0
                model.train()
                model_optim.zero_grad()
                epcoh_start_t = time.time()

                for batch_idx, (batch_x, batch_y, _, _) in enumerate(train_loader):
                    iter_count += 1
                    batch_x = batch_x.float().to(device)
                    batch_y = batch_y.float().to(device)
                    outputs = model(batch_x)
                    f_dim = -1 if args.features == 'MS' else 0
                    outputs = outputs[:, -args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -args.pred_len:, f_dim:]

                    if args.task_loss == 'l1':
                        task_loss = mae_metric(outputs, batch_y)
                    elif args.task_loss =='smooth_l1':
                        task_loss = smooth_l1_metric(outputs, batch_y)
                    elif args.task_loss =='mse':
                        task_loss = mse_metric(outputs, batch_y)

                    model_optim.zero_grad()
                    task_loss.backward()
                    model_optim.step()

                    train_loss += task_loss.cpu().detach().item()
                    if batch_idx % 20 == 0:
                        print(f"Epoch {epoch + 1} [{batch_idx}/{len(train_loader)}, {time.time() - epcoh_start_t:.2f}s]| Train MAE Loss: {train_loss / (batch_idx + 1):.7f}", end='\r')
                        
                vali_mse_loss, vali_mae_loss = vali(args, model, vali_data, vali_loader, mse_metric, mae_metric, device)
                test_mse_loss, test_mae_loss = vali(args, model, test_data, test_loader, mse_metric, mae_metric, device)
                print('')

                logger.info(f"Epoch {epoch + 1} | Train Loss: {train_loss / len(train_loader):.7f} | "f"Vali MSE Loss: {vali_mse_loss:.7f} | Test MSE Loss:{test_mse_loss:.7f} | Test MAE Loss:{test_mae_loss:.7f}")

                if args.cos:
                    scheduler.step()
                    logger.info(f"Updating learning rate to: {model_optim.param_groups[0]['lr']:.10f}")
                else:
                    adjust_learning_rate(model_optim, epoch + 1, args)

                early_stopping(vali_mse_loss, model, check_path)
                if early_stopping.early_stop:
                    print("Early stopping")
                    break

            if args.zero_shot:   
                setting_zs = '{}_zs{}_{}_{}_sl{}_pl{}'.format(
                    args.task_name, args.zero_shot, args.data, args.target_data, args.seq_len, args.pred_len
                    )
                print(setting_zs)
                args.data_path = f"{args.target_data}.csv"
            logger_zs = makeup_logging(setting_zs)
            test_data, test_loader = data_provider(args, 'test')
            mse_metric = nn.MSELoss()
            mae_metric = nn.L1Loss()
            test_mse_loss, test_mae_loss = vali(args, model, test_data, test_loader, mse_metric, mae_metric, device)
            logger_zs.info(f"Test MSE Loss:{test_mse_loss:.7f} | Test MAE Loss:{test_mae_loss:.7f}")

    else:
        ii = 0
        setting = '{}_{}_{}_sl{}_pl{}_tl{}_clus{}_lr{}_lradj{}_cos{}_bs{}_pct{}_lrd{}_cmt{}'.format(
            args.task_name, args.data, args.model, args.seq_len, args.pred_len, args.task_loss, args.cluster_num, args.learning_rate, args.lradj, args.cos, args.batch_size, args.percent, args.lr_decay, args.model_comment)
        print(setting)
        check_dir = os.path.join('checkpoints', setting)
        check_path = os.path.join(check_dir, 'checkpoint')
        model = MGSAA.Model(args).float()
        model = model.to(device)
        model.load_state_dict(torch.load(check_path))
        if args.zero_shot:
            setting_zs = '{}_zs{}_{}_{}_sl{}_pl{}'.format(
                    args.task_name, args.zero_shot, args.data, args.target_data, args.seq_len, args.pred_len
                    )
            print(setting_zs)
            args.data_path = f"{args.target_data}.csv"
            args.data = args.target_data
        logger_zs = makeup_logging(setting_zs)
        test_data, test_loader = data_provider(args, 'test')
        mse_metric = nn.MSELoss()
        mae_metric = nn.L1Loss()
        test_mse_loss, test_mae_loss = vali(args, model, test_data, test_loader, mse_metric, mae_metric, device)
        logger_zs.info(f"Test MSE Loss:{test_mse_loss:.7f} | Test MAE Loss:{test_mae_loss:.7f}")

if __name__ == '__main__':
    main()