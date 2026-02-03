conda activate ACMDM

### setup
- copy 'text_mot_match' and 'text_mot_match__ABS' from ACMDM
- Batch back_process (modified back_process.py)



# Train VQ
python train_vq.py --name rvq_abs_causalDec1_nb2048_2 --gpu_id 5 --dataset_name t2m --batch_size 256 --num_quantizers 6  --max_epoch 50 --quantize_dropout_prob 0.2 --gamma 0.05 --nb_code 2048 --code_dim 128

# Train Trans
python train_t2m_transformer.py --name mtrans3_casualDec2048_bestFID --gpu_id 6 --dataset_name t2m --batch_size 64 --vq_name rvq_abs_causalDec1_nb2048_2

# Train Residual
python train_res_transformer.py --name rtrans_3_casualDec2048_bestFID  --gpu_id 4 --dataset_name t2m --batch_size 64 --vq_name rvq_abs_causalDec1_nb2048_2 --cond_drop_prob 0.2 --share_weight


# Eval VQ
python eval_t2m_vq.py --gpu_id 7 --name rvq_abs_causalDec1_nb2048_2 --dataset_name t2m --ext 6layers

# Eval All
python eval_t2m_trans_res.py --res_name rtrans_1_casualDec512_bestFID_log --dataset_name t2m --name mtrans2_casualDec512_bestFID_log --gpu_id 5 --cond_scale 4 --time_steps 10 --ext 2_with_res