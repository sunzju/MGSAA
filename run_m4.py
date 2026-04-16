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
import pandas
import os
import logging
import seaborn as sns
import matplotlib.pyplot as plt

from model import MGSAA
from data_provider.data_factory import data_provider
from data_provider.m4 import M4Meta
from utils.m4_summary import M4Summary
from utils.tools import EarlyStopping, adjust_learning_rate, vali, test
from utils.losses import smape_loss, mape_loss, mase_loss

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
    parser.add_argument('--is_training', type=int, default=1, help='status')
    parser.add_argument('--model', type=str, default='MGSAA', help='model name')
    parser.add_argument('--seed', type=int, default=2025, help='random seed')
    parser.add_argument('--gpt2_path', type=str, default="/home/ssm/gpt2", help='root path of gpt2')
    parser.add_argument('--device', type=str, default='cuda:0', help='device')
    parser.add_argument('--model_comment', type=str, default='0', help='prefix when saving test results')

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
    
    return parser.parse_args()

def main():
    fix_seed = 2025
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    args = parse_args()

    if args.data == 'm4':  # Up to M4 config
        args.pred_len = M4Meta.horizons_map[args.seasonal_patterns]  
        args.seq_len = 2 * args.pred_len
        args.label_len = args.pred_len
        args.frequency_map = M4Meta.frequency_map[args.seasonal_patterns]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ii in range(args.itr):
        setting = '{}_{}_sp{}_ft{}_clus{}_sl{}_pl{}_patch{}_tl{}_lr{}_lradj{}_cos{}_bs{}_{}_cmt{}'.format(
            args.task_name, args.data, args.seasonal_patterns, args.features, args.cluster_num, args.seq_len, args.pred_len, args.patch_len, args.task_loss, args.learning_rate, args.lradj, args.cos, args.batch_size, ii, args.model_comment)
        print(setting)
        logger = makeup_logging(setting)

        train_data, train_loader = data_provider(args, 'train')
        vali_data, vali_loader = data_provider(args, 'val')
        test_data, test_loader = data_provider(args, 'test')

        model = MGSAA.Model(args).float()
        model = model.to(device)
        
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs!")
            model = nn.DataParallel(model)  

        check_path = os.path.join(args.checkpoints, setting)
        if not os.path.exists(check_path):
            os.makedirs(check_path)

        early_stopping = EarlyStopping(patience=args.patience, verbose=True)  
        trained_parameters = [p for p in model.parameters() if p.requires_grad]
        model_optim = optim.Adam(trained_parameters, lr=args.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(model_optim, T_max=10, eta_min=1e-7)
        criterion = smape_loss()

        for epoch in range(args.train_epochs):
            iter_count = 0
            train_task_loss = 0.0
            model.train()
            model_optim.zero_grad()
            epcoh_start_t = time.time()

            for batch_idx, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1

                batch_x = batch_x.float().to(device)
                batch_y = batch_y.float().to(device)
                batch_y_mark = batch_y_mark.float().to(device)
                outputs = model(batch_x)
                f_dim = -1 if args.features == 'MS' else 0
                outputs = outputs[:, -args.pred_len:, f_dim:]
                batch_y = batch_y[:, -args.pred_len:, f_dim:]
                batch_y_mark = batch_y_mark[:, -args.pred_len:, f_dim:]

                task_loss = criterion(batch_x, args.frequency_map, outputs, batch_y, batch_y_mark)
                model_optim.zero_grad()
                task_loss.backward()
                model_optim.step()

                train_task_loss += task_loss.mean().cpu().detach().item()
                
                if batch_idx % 20 == 0:
                    print(f"Epoch {epoch + 1} [{batch_idx}/{len(train_loader)}, {time.time() - epcoh_start_t:.2f}s]| Train SMAPE Loss: {train_task_loss / (batch_idx + 1):.7f}", end='\r')
                    
            vali_loss = test(args, model, train_loader, vali_loader, criterion, device)
            test_loss = vali_loss
            print('')

            logger.info(f"Epoch {epoch + 1} | Train SMAPE Loss: {train_task_loss / len(train_loader):.7f} | "f"Vali SMAPE Loss: {vali_loss:.7f} | Test SMAPE Loss:{test_loss:.7f}")

            if args.cos:
                scheduler.step()
                logger.info(f"lr: {model_optim.param_groups[0]['lr']:.10f}")
            else:
                adjust_learning_rate(model_optim, epoch + 1, args)

            early_stopping(vali_loss, model, check_path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

        # ===== test =====
        print('Testing')
        best_model_path = check_path + '/' + 'checkpoint'
        model.load_state_dict(torch.load(best_model_path))

        x, _ = train_loader.dataset.last_insample_window()
        y = test_loader.dataset.timeseries
        x = torch.tensor(x, dtype=torch.float32).to(device)
        x = x.unsqueeze(-1)
        model.eval()

        with torch.no_grad():
            B, _, C = x.shape
            outputs = torch.zeros((B, args.pred_len, C)).float().to(device)
            id_list = np.arange(0, B, 100)
            id_list = np.append(id_list, B)
            for i in range(len(id_list) - 1):
                outputs[id_list[i]:id_list[i + 1], :, :] = model(x[id_list[i]:id_list[i + 1]])
                if id_list[i] % 1000 == 0:
                    print(id_list[i])

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            outputs = outputs.detach().cpu().numpy()
            preds = outputs
            trues = y
            x = x.detach().cpu().numpy()

        print('test shape:', preds.shape)

        # result save
        folder_path = './m4_results/' + args.model + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        forecasts_df = pandas.DataFrame(preds[:, :, 0], columns=[f'V{i + 1}' for i in range(args.pred_len)])
        forecasts_df.index = test_loader.dataset.ids[:preds.shape[0]]
        forecasts_df.index.name = 'id'
        forecasts_df.set_index(forecasts_df.columns[0], inplace=True)
        forecasts_df.to_csv(folder_path + args.seasonal_patterns + '_forecast.csv')
        print(args.model)

        file_path = folder_path
        if 'Weekly_forecast.csv' in os.listdir(file_path) \
                and 'Monthly_forecast.csv' in os.listdir(file_path) \
                and 'Yearly_forecast.csv' in os.listdir(file_path) \
                and 'Daily_forecast.csv' in os.listdir(file_path) \
                and 'Hourly_forecast.csv' in os.listdir(file_path) \
                and 'Quarterly_forecast.csv' in os.listdir(file_path):
            m4_summary = M4Summary(file_path, args.root_path)
            # m4_forecast.set_index(m4_winner_forecast.columns[0], inplace=True)
            smape_results, owa_results, mape, mase = m4_summary.evaluate()
            print('smape:', smape_results)
            print('mape:', mape)
            print('mase:', mase)
            print('owa:', owa_results)
        else:
            print('After all 6 tasks are finished, you can calculate the averaged index')

if __name__ == '__main__':
    main()