import os
import random
import time
import argparse

import numpy as np
import torch
import torch_geometric
from torchmetrics.functional import auroc
from torcheval.metrics import BinaryAccuracy

from pytorch_metric_learning import losses
from pytorch_metric_learning.distances import DotProductSimilarity

from MIPDataset import GraphDataset
from model import GATPolicy

#this file is to train a predict model. given a instance's bipartite graph as input, the model predict the binary distribution.

parser = argparse.ArgumentParser()
parser.add_argument('--taskName', type=str, default="CA_2000_4000")
parser.add_argument('--pretrainModel', type=str, default=None)
parser.add_argument('--temp',type=float, default=0.07)
parser.add_argument('--perturb',type=float, default=0.05)
parser.add_argument('--loss',type=str, default='bceloss') # "infoNCEloss"
parser.add_argument('--fracdata',type=int, default=200)
parser.add_argument('--weight', type=bool, default=False)
parser.add_argument('--negex', type=str,default="iLB") # can be "iLB" or "perturb"
parser.add_argument('--instance_dir', type=str)
parser.add_argument('--result_dir', type=str)

args = parser.parse_args()
loss_function = args.loss

#set folder
train_task=args.taskName
if not os.path.isdir(f'./train_logs'):
    os.mkdir(f'./train_logs')
if not os.path.isdir(f'./train_logs/{train_task}'):
    os.mkdir(f'./train_logs/{train_task}')
if not os.path.isdir(f'./models'):
    os.mkdir(f'./models')
if not os.path.isdir(f'./models/{train_task}'):
    os.mkdir(f'./models/{train_task}')
model_save_path = f'./models/{train_task}/'
log_save_path = f"train_logs/{train_task}/"
log_file = open(f'{log_save_path}{train_task}_train.log', 'wb')

#set params
LEARNING_RATE = 0.00005
NB_EPOCHS = 1500
BATCH_SIZE = 32
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

infoNCE_loss_function = losses.NTXentLoss(temperature=args.temp, distance=DotProductSimilarity()).to(DEVICE)
bce_loss = torch.nn.BCELoss().to(DEVICE)

sample_names = os.listdir(args.result_dir)
sample_files = [(os.path.join(args.instance_dir,name).replace('.sol',''), os.path.join(args.result_dir,name)) for name in sample_names]
sample_files = sorted(sample_files)
    
random.seed(67)
random.shuffle(sample_files)

sample_files = sample_files[:args.fracdata]

train_files = sample_files[int(0.2 * len(sample_files)):]
valid_files = sample_files[:int(0.20 * len(sample_files))]

print("Training on", int(0.80 * len(sample_files)), "instances")
print("Validating on", int(0.2 * len(sample_files)), "instances")

train_data = GraphDataset(train_files, args)
valid_data = GraphDataset(valid_files, args)

train_loader = torch_geometric.loader.DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
valid_loader = torch_geometric.loader.DataLoader(valid_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

PredictModel = GATPolicy().to(DEVICE)

if not args.pretrainModel is None:
    PredictModel.load_state_dict(torch.load(args.pretrainModel), strict=False)
    print(f"loaded model from {args.pretrainModel}")

def train(predict, data_loader, optimizer=None,weight_norm=1, loss_function = "bceloss"):
    """
    This function will process a whole epoch of training or validation, depending on whether an optimizer is provided.
    """

    if optimizer:
        predict.train()
    else:
        predict.eval()
    mean_loss = 0
    mean_cl_loss = 0
    mean_auc = 0
    mean_auc0 = 0
    mean_final_loss = 0
    mean_acc = 0
    n_samples_processed = 0
    with torch.set_grad_enabled(optimizer is not None):
        for step, batch in enumerate(data_loader):
            batch = batch.to(DEVICE)
            # get target solutions in list format
            solInd = batch.nsols
            if loss_function in ['infoNCEloss', 'hybrid']: 
                negInd = batch.nnegsamples
            target_sols = []
            target_vals = []
            target_negs = []
            instances = []
            solEndInd = 0
            valEndInd = 0
            negSampEndInd = 0
            for i in range(solInd.shape[0]):#for in batch
                nvar = len(batch.varInds[i][0][0])
                solStartInd = solEndInd
                solEndInd = solInd[i] * nvar + solStartInd
                valStartInd = valEndInd
                valEndInd = valEndInd + solInd[i]
                
                sols = batch.solutions[solStartInd:solEndInd].reshape(-1, nvar)
                vals = batch.objVals[valStartInd:valEndInd]

                target_sols.append(sols)
                target_vals.append(vals)
                
                if loss_function in ['infoNCEloss', 'hybrid']:
                    negSampStartInd = negSampEndInd 
                    negSampEndInd = negInd[i] * nvar + negSampStartInd
                    negs = batch.negsamples[negSampStartInd:negSampEndInd].reshape(-1, nvar)
                    target_negs.append(negs)
                else:
                    target_negs.append(None)


            # Compute the logits (i.e. pre-softmax activations) according to the policy on the concatenated graphs
            batch.constraint_features[torch.isinf(batch.constraint_features)] = 10 #remove nan value
            #predict the binary distribution, BD
            BD = predict(
                batch.constraint_features,
                batch.edge_index,
                batch.edge_attr,
                batch.variable_features,
            )
            BD = BD.sigmoid()
    
            # compute loss
            loss = 0
            # calculate weights
            index_arrow = 0
            embeddings = None
            # print("start calculate loss  :")
            total_samples = 0
            anchor_positive = []
            positive_idx = []
            anchor_negative = []
            negative_idx = []
            
            tmp_CL_loss_sum = 0
            auc_loss = 0
            auc_count = 0
            binary_acc = 0
            for ind,(sols,vals,negs) in enumerate(zip(target_sols,target_vals, target_negs)):

                #compute weight
                n_vals = vals
                exp_weight = torch.exp(-n_vals/weight_norm)
                #print("min", min(exp_weight), "max", max(exp_weight))
                weight = exp_weight/exp_weight.sum()
                
                # get a binary mask
                varInds = batch.varInds[ind]
                varname_map=varInds[0][0]
                b_vars=varInds[1][0].long()

                #get binary variables
                sols = sols[:,varname_map][:,b_vars]

                # cross-entropy
                n_var = batch.ntvars[ind]
                pre_sols = BD[index_arrow:index_arrow + n_var].squeeze()[b_vars]
                index_arrow = index_arrow + n_var
                pos_loss = -(pre_sols+ 1e-8).log()[None,:]*(sols==1).float()
                neg_loss = -(1-pre_sols + 1e-8).log()[None,:]*(sols==0).float()
                sum_loss = pos_loss + neg_loss

                sample_loss = sum_loss*weight[:,None]
                loss += sample_loss.sum()
                metric = BinaryAccuracy(threshold = 0.5)
                if sols.shape[1] == 0: continue
                for l in range(sols.shape[0]):
                    metric.update(pre_sols, sols[l].int())
                    binary_acc += metric.compute().item() / sols.shape[0]
                    auc_loss += auroc(pre_sols, sols[l].int(), task="binary").item() / sols.shape[0]
                auc_count += 1

                if loss_function in ['infoNCEloss', 'hybrid']:
                    negs = negs[:,varname_map][:,b_vars]
                    
                    if args.weight == True:
                        positive_sample_weights = n_vals/weight_norm 
                        cur_embeddings = torch.cat([pre_sols.reshape(1,-1), sols * positive_sample_weights[:,None], negs * positive_sample_weights[:,None]])
                    else:
                        cur_embeddings = torch.cat([pre_sols.reshape(1,-1), sols, negs])

                    anchor_positive = anchor_positive + [total_samples] * sols.shape[0]
                    anchor_negative = anchor_negative + [total_samples] * negs.shape[0]
                    positive_idx = positive_idx + list(range(total_samples + 1, total_samples + 1 + sols.shape[0]))
                    negative_idx = negative_idx + list(range(total_samples + 1 + sols.shape[0], total_samples + 1 + sols.shape[0] + negs.shape[0]))
                    total_samples += 1 + sols.shape[0] + negs.shape[0]

                    if embeddings is None:
                        embeddings = cur_embeddings
                    else:
                        embeddings = torch.cat([embeddings,cur_embeddings])
            
            if loss_function in ['infoNCEloss', 'hybrid']:
                triplets = (torch.tensor(anchor_positive).to(DEVICE), torch.tensor(positive_idx).to(DEVICE), torch.tensor(anchor_negative).to(DEVICE), torch.tensor(negative_idx).to(DEVICE))
                CL_loss = infoNCE_loss_function(embeddings, indices_tuple = triplets)

            if optimizer is not None:
                optimizer.zero_grad()
                if loss_function == "bceloss":
                    loss.backward()
                elif loss_function == "infoNCEloss":
                    CL_loss.backward()
                elif loss_function == 'hybrid':
                    final_loss = loss/5000. + CL_loss
                    final_loss.backward()
                optimizer.step()
            
            mean_auc += auc_loss 
            mean_acc += binary_acc

            mean_loss += loss.item()
            if loss_function in ['infoNCEloss', 'hybrid']:
                mean_cl_loss += CL_loss.item()

            if loss_function == "bceloss":
                mean_final_loss = mean_loss
            elif loss_function == "infoNCEloss":
                mean_final_loss = mean_cl_loss
            elif loss_function == 'hybrid':
                final_loss = loss/5000. + CL_loss
                mean_final_loss += final_loss
            n_samples_processed += batch.num_graphs
    mean_loss /= n_samples_processed
    mean_auc /= n_samples_processed
    mean_cl_loss /= n_samples_processed
    mean_final_loss /= n_samples_processed
    mean_acc /= n_samples_processed

    print("mean_auc", mean_auc, "bin acc", mean_acc)

    return mean_final_loss, mean_auc, mean_acc

optimizer = torch.optim.Adam(PredictModel.parameters(), lr=LEARNING_RATE)
best_val_loss = 99999
weight_norm = -200

for epoch in range(NB_EPOCHS):
    print(f"Start epoch {epoch}")
    begin=time.time()
    main_train_loss, train_auc, train_acc = train(PredictModel, train_loader, optimizer,weight_norm, loss_function=loss_function)
    print(f"Epoch {epoch} Train loss: {main_train_loss:0.3f} Train AUC: {train_auc:0.3f} Train ACC: {train_acc:0.3f}")
    main_valid_loss, valid_auc, valid_acc = train(PredictModel, valid_loader, None,weight_norm, loss_function=loss_function)
    print(f"Epoch {epoch} Valid loss: {main_valid_loss:0.3f} Valid AUC: {valid_auc:0.3f} Valid ACC: {valid_acc:0.3f}")
        
    if main_valid_loss<best_val_loss:
        best_val_loss = main_valid_loss
        torch.save(PredictModel.state_dict(),model_save_path+'model_best.pth')
    torch.save(PredictModel.state_dict(), model_save_path+'model_last.pth')
    st = f'@epoch{epoch}  Train loss: {main_train_loss} Train AUC: {train_auc} Train ACC: {train_acc} Valid loss: {main_valid_loss} Valid AUC: {valid_auc} Valid ACC: {valid_acc} TIME:{time.time()-begin}\n'
    print(st,"\n===================")
    log_file.write(st.encode())
    log_file.flush()
print('done')