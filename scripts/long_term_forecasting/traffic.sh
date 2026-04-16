export CUDA_VISIBLE_DEVICES=0

seq_len=96
model=MGSAA

for pred_len in 96 192 336 720
do

python run_exp.py \
    --root_path ./datasets/traffic/ \
    --data_path traffic.csv \
    --is_training 1 \
    --task_name long_term_forecast \
    --data Traffic \
    --dropout 0.1 \
    --seq_len $seq_len \
    --label_len 0 \
    --pred_len $pred_len \
    --cluster_num 16 \
    --topk 50 \
    --task_loss smooth_l1 \
    --batch_size 32 \
    --learning_rate 0.001 \
    --lradj type1 \
    --lr_decay 0.5 \
    --train_epochs 50 \
    --itr 1 \
    --model $model \
    --patience 3

echo '====================================================================================================================='
done