export CUDA_VISIBLE_DEVICES=2,3

# Monthly
python -u run_m4.py \
    --task_name short_term_forecast \
    --is_training 1 \
    --root_path ./datasets/m4 \
    --seasonal_patterns Monthly \
    --data m4 \
    --features M \
    --cluster_num 32 \
    --topk 50 \
    --patch_len 4 \
    --stride 2 \
    --dropout 0 \
    --train_epochs 100 \
    --batch_size 64 \
    --learning_rate 5e-4 \
    --lradj type1 \
    --cos 1 \
    --patience 20
echo '====================================================================================================================='

# Quarterly
python -u run_m4.py \
    --task_name short_term_forecast \
    --is_training 1 \
    --root_path ./datasets/m4 \
    --seasonal_patterns Quarterly \
    --data m4 \
    --features M \
    --cluster_num 32 \
    --topk 50 \
    --patch_len 4 \
    --stride 2 \
    --dropout 0 \
    --train_epochs 100 \
    --batch_size 64 \
    --learning_rate 5e-4 \
    --lradj type1 \
    --cos 1 \
    --patience 20
echo '====================================================================================================================='

# Yearly
python -u run_m4.py \
    --task_name short_term_forecast \
    --is_training 1 \
    --root_path ./datasets/m4 \
    --seasonal_patterns Yearly \
    --data m4 \
    --features M \
    --cluster_num 32 \
    --topk 50 \
    --patch_len 4 \
    --stride 2 \
    --dropout 0.1 \
    --train_epochs 100 \
    --batch_size 64 \
    --learning_rate 5e-4 \
    --lradj type1 \
    --cos 1 \
    --patience 20
echo '====================================================================================================================='

# Daily
python -u run_m4.py \
    --task_name short_term_forecast \
    --is_training 1 \
    --root_path ./datasets/m4 \
    --seasonal_patterns Daily \
    --data m4 \
    --features M \
    --cluster_num 32 \
    --topk 50 \
    --patch_len 4 \
    --stride 2 \
    --dropout 0.1 \
    --train_epochs 100 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --lradj type1 \
    --cos 1 \
    --patience 20
echo '====================================================================================================================='

# Hourly
python -u run_m4.py \
    --task_name short_term_forecast \
    --is_training 1 \
    --root_path ./datasets/m4 \
    --seasonal_patterns Hourly \
    --data m4 \
    --features M \
    --cluster_num 32 \
    --topk 50 \
    --patch_len 4 \
    --stride 2 \
    --dropout 0.1 \
    --train_epochs 100 \
    --batch_size 64 \
    --learning_rate 5e-4 \
    --lradj type1 \
    --cos 1 \
    --patience 20
echo '====================================================================================================================='

# Weekly
python -u run_m4.py \
    --task_name short_term_forecast \
    --is_training 1 \
    --root_path ./datasets/m4 \
    --seasonal_patterns Weekly \
    --data m4 \
    --features M \
    --cluster_num 32 \
    --topk 50 \
    --patch_len 4 \
    --stride 2 \
    --dropout 0.1 \
    --train_epochs 100 \
    --batch_size 64 \
    --learning_rate 5e-4 \
    --lradj type1 \
    --cos 1 \
    --patience 20
echo '====================================================================================================================='