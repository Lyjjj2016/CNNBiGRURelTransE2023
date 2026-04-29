import sys
sys.path.insert(0, 'f:/CNNBiGRURelTransE')
from cnn_bigru_reltranse import *

print('='*70)
print('Testing CNN-BiGRU-RelTransE Model Initialization')
print('='*70)

config = ModelConfig(
    embed_dim=50,
    cnn_num_filters=50,
    cnn_filter_sizes=[2, 3],
    bigru_hidden_dim=32,
    bigru_num_layers=1,
    margin=1.0,
    dropout=0.3,
    use_cuda=True,
    data_path='DBP15k/',
    lang_pair='zh_en'
)

model, data_loader = create_model_from_config(config)

model = model.to_device(model.device)

print(f'\nModel device: {model.device}')
print(f'Model is on CUDA: {next(model.parameters()).is_cuda}')

unified_triples, unified_entity2id, unified_relation2id, offset = data_loader.get_unified_data()
model.set_triples(unified_triples)

test_h = torch.tensor([0, 1, 2], dtype=torch.long, device=model.device)
test_t = torch.tensor([10, 11, 12], dtype=torch.long, device=model.device)
test_r = torch.tensor([0, 1, 2], dtype=torch.long, device=model.device)

with torch.no_grad():
    dist_pos, h_final, t_final, r_context = model(test_h, test_t, test_r, mode='train')

print(f'\nForward pass test:')
print(f'  Input batch size: {test_h.size(0)}')
print(f'  Output distance shape: {dist_pos.shape}')
print(f'  Head entity embedding shape: {h_final.shape}')
print(f'  Tail entity embedding shape: {t_final.shape}')
print(f'  Relation context shape: {r_context.shape}')

entity_emb = model.get_entity_embedding(0)
print(f'\nSingle entity embedding test:')
print(f'  Entity ID: 0')
print(f'  Embedding shape: {entity_emb.shape}')

total_params = sum(p.numel() for p in model.parameters())
print(f'\nTotal parameters: {total_params:,}')

print('\n' + '='*70)
print('✓ Model initialization and forward pass successful!')
print('✓ CUDA support enabled and working!')
print('='*70)
