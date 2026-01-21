conda activate ACMDM

### setup
- copy 'text_mot_match' and 'text_mot_match__ABS' from ACMDM
- Batch back_process (modified back_process.py)



# Train VQ
python train_vq.py --name rvq_abs_causalEncDec4_nb2048 --gpu_id 4 --dataset_name t2m --batch_size 256 --num_quantizers 6  --max_epoch 50 --quantize_dropout_prob 0.2 --gamma 0.05 --nb_code 2048 --code_dim 128



# Eval VQ
python eval_t2m_vq.py --gpu_id 3 --name rvq_abs_causalEncDec2_nb1024 --dataset_name t2m --ext temp
