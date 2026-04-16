export CUDA_VISIBLE_DEVICES=1
seq_len=96
model=MGSAA

for pred_len in 96 192 336 720
do
python run_exp.py \
    --root_path ./datasets/weather/ \
    --data_path weather.csv \
    --is_training 1 \
    --task_name long_term_forecast \
    --data Weather \
    --dropout 0.1 \
    --seq_len $seq_len \
    --topk 50 \
    --label_len 0 \
    --pred_len $pred_len \
    --cluster_num 32 \
    --task_loss l1 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --lradj type1 \
    --lr_decay 0.75 \
    --train_epochs 50 \
    --itr 1 \
    --model $model \
    --patience 5
echo '====================================================================================================================='
done


