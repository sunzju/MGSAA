export CUDA_VISIBLE_DEVICES=0

seq_len=96
model=MGSAA

CUDA_LAUNCH_BLOCKING=1
python run_exp.py \
    --root_path ./datasets/ETT-small/ \
    --data_path ETTh1.csv \
    --is_training 1 \
    --task_name long_term_forecast \
    --data ETTh1 \
    --seq_len $seq_len \
    --topk 50 \
    --label_len 0 \
    --pred_len 96 \
    --cluster_num 32 \
    --task_loss l1 \
    --batch_size 32 \
    --learning_rate 0.0001 \
    --lradj type1 \
    --lr_decay 0.6 \
    --train_epochs 50 \
    --itr 1 \
    --model $model \
    --patience 5
echo '====================================================================================================================='

python run_exp.py \
    --root_path ./datasets/ETT-small/ \
    --data_path ETTh1.csv \
    --is_training 1 \
    --task_name long_term_forecast \
    --data ETTh1 \
    --seq_len $seq_len \
    --topk 50 \
    --label_len 0 \
    --pred_len 192 \
    --cluster_num 32 \
    --task_loss l1 \
    --batch_size 64 \
    --learning_rate 0.0001 \
    --lradj type1 \
    --lr_decay 0.6 \
    --train_epochs 50 \
    --itr 1 \
    --model $model \
    --patience 5
echo '====================================================================================================================='

python run_exp.py \
    --root_path ./datasets/ETT-small/ \
    --data_path ETTh1.csv \
    --is_training 1 \
    --task_name long_term_forecast \
    --data ETTh1 \
    --seq_len $seq_len \
    --topk 50 \
    --label_len 0 \
    --pred_len 336 \
    --cluster_num 32 \
    --task_loss l1 \
    --batch_size 128 \
    --learning_rate 0.0001 \
    --lradj type1 \
    --lr_decay 0.6 \
    --train_epochs 50 \
    --itr 1 \
    --model $model \
    --patience 5
echo '====================================================================================================================='

python run_exp.py \
    --root_path ./datasets/ETT-small/ \
    --data_path ETTh1.csv \
    --is_training 1 \
    --task_name long_term_forecast \
    --data ETTh1 \
    --seq_len $seq_len \
    --topk 50 \
    --label_len 0 \
    --pred_len 720 \
    --cluster_num 32 \
    --task_loss l1 \
    --batch_size 256 \
    --learning_rate 0.001 \
    --lradj type1 \
    --lr_decay 0.5 \
    --train_epochs 50 \
    --itr 1 \
    --model $model \
    --patience 5
echo '====================================================================================================================='
