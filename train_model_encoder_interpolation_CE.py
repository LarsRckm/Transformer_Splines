import torch 
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
import numpy as np

from pathlib import Path
from tqdm import tqdm
import warnings
import os

from model import build_encoder_interpolation_uknToken_projection
from config import *
from dataset_timeSeries import TimeSeriesDataset_Interpolation_roundedInput
from useful import value_to_index_dict, index_to_value_dict


def get_ds_timeSeries(config):
    train_count = config["train_count"]
    val_count = config["val_count"]
    x_values = np.arange(0, config["number_x_values"])
    v2i_dict = value_to_index_dict(config["vocab_size"], config["extra_tokens"])

    train_ds = TimeSeriesDataset_Interpolation_roundedInput(train_count, x_values, config, v2i_dict)
    val_ds = TimeSeriesDataset_Interpolation_roundedInput(val_count, x_values, config, v2i_dict)

    train_dataloader = DataLoader(train_ds, batch_size=config['batch_size'])
    val_dataloader = DataLoader(val_ds, batch_size=1)

    return train_dataloader, val_dataloader, x_values.shape[0], len(v2i_dict)

def get_model_timeSeries(config, seq_len, vocab_size_src):
    model = build_encoder_interpolation_uknToken_projection(
        vocab_size_src, 
        seq_len, 
        config["d_model"], 
        dropout=config["dropout"],
        n_spline_coeffs=config["n_spline_coeffs"]
    )
    return model

def run_validation_TimeSeries(model,validation_dl, device, num_examples, config, epoch_nr):
    model.eval()
    count = 0
    df = pd.DataFrame()

    with torch.no_grad():
        for batch in validation_dl:
            modelInputToken = batch['noisy_TimeSeries'].to(device)                        #(Batch,seq_len) --> index shape
            modelInputInterpolationToken = batch['interpolation_noisy_TimeSeries'].to(device)  #(Batch,seq_len) --> index shape
            noise_std = batch["noise_std"]                                              #(Batch) --> float shape
            div_term = batch["div_term"].to(device)                                     #(Batch) --> float shape
            min_value = batch["min_value"].to(device)                                   #(Batch) --> float shape
            groundTruth_denormalized = batch["groundTruth_denormalized"].to(device)     #(Batch,seq_len) --> float shape
            mask = batch["mask"].to(device)                                             #(Batch) --> float shape
            modelInputDenormalized = batch["denormalized_noisy_TimeSeries"].to(device)


            assert modelInputToken.size(0) == 1, "Batch size needs to be 1"


            # Encoder forward pass
            if(config["remove_parts"]):              
                encoder_output = model.encode(modelInputInterpolationToken, None)
            else:
                encoder_output = model.encode(modelInputToken, None)
            
            # Projection zu B-Spline Koeffizienten (aggregiert über Sequenz)
            proj_output = model.project(encoder_output)  # (Batch, seq_len, d_model) --> (Batch, n_spline_coeffs)
            spline_coeffs = proj_output  # (Batch, n_spline_coeffs)
            
            # Wende B-Spline-Interpolation an (konsistent mit Training)
            reconstructed_scaled = model.interpolate(spline_coeffs)  # (Batch, seq_len)
            
            # Denormalisieren
            model_out = reconstructed_scaled[0] * div_term[0] + min_value[0]  # denormalisiert

            df.loc[:,f"noise_{count}"] = modelInputDenormalized[0,:].cpu().numpy()                   #index form
            df.loc[:,f"groundTruth_{count}"] = groundTruth_denormalized[0,:].cpu().numpy()  #float form (denormalized)
            df.loc[:,f"prediction_{count}"] = model_out[:].cpu().numpy()                    #float form (denormalized)
            df.loc[0,f"min_value_{count}"] = min_value[0].cpu().numpy()                     #float form
            df.loc[0,f"div_term_{count}"] = div_term[0].cpu().numpy()                       #float form
            df.loc[0,f"noise_std_{count}"] = noise_std[0].cpu().numpy()                     #float form
            df.loc[:,f"mask_{count}"] = mask[0,:].cpu().numpy()                             #float form
            count +=1
            if count == num_examples:
                df.to_csv(f"results_val/val_epoch_{epoch_nr}.csv", index=False)
                break
    
        result_df = pd.DataFrame()
        df = pd.read_csv(f"results_val/heat_map_data.csv")
        min_val = torch.tensor(df["min_value"]).to(device)
        div_term = torch.tensor(df["div_term"]).to(device)
        
        encoder_input = torch.tensor(df["noisy_TimeSeries"]).unsqueeze(0).to(device) 
        encoder_output = model.encode(encoder_input, None)
        proj_output = model.project(encoder_output)
        spline_coeffs = proj_output  # (Batch, n_spline_coeffs)
        reconstructed_scaled = model.interpolate(spline_coeffs)  # Apply B-Spline
        model_out = reconstructed_scaled[0] * div_term + min_val  # denormalisiert
        result_df["model_out"] = model_out.cpu().numpy()

        encoder_input = torch.tensor(df["noisy_TimeSeries_removed"]).unsqueeze(0).to(device) 
        encoder_output = model.encode(encoder_input, None)
        proj_output = model.project(encoder_output)
        spline_coeffs = proj_output  # (Batch, n_spline_coeffs)
        reconstructed_scaled = model.interpolate(spline_coeffs)  # Apply B-Spline
        model_out = reconstructed_scaled[0] * div_term + min_val  # denormalisiert
        result_df["model_out_interpolation"] = model_out.cpu().numpy()

        result_df.to_csv(f"results_val/val_data_epoch_{epoch_nr}.csv", index=False)




def train_model_TimeSeries_paper(config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device {device}")
    Path(config['model_folder']).mkdir(parents=True, exist_ok=True)

    os.makedirs("weights/", exist_ok=True)
    os.makedirs("results_train", exist_ok=True)
    os.makedirs("results_val", exist_ok=True)
    
    train_dataloader, val_dataloader, seq_len, vocab_size_src = get_ds_timeSeries(config)
    model = get_model_timeSeries(config, seq_len, vocab_size_src).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], eps=1e-9, weight_decay=1e-4)

    train_count = config["train_count"]
    batch_size = config["batch_size"]
    num_epochs = config["num_epochs"]

    total_steps = num_epochs * (train_count // batch_size)
    warmup_steps = int(0.05 * total_steps)

    scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer,
    schedulers=[
        torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, total_iters=warmup_steps
        ),
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=1e-5
        )
    ],
    milestones=[warmup_steps]
)


    initial_epoch = 0
    global_step = 0

    # load latest model and start from there
    preload = config['preload']
    model_filename = latest_weights_file_path(config) if preload == 'latest' else get_weights_file_path(config, preload) if preload else None
    if model_filename:
        print(f'Preloading model {model_filename}')
        state = torch.load(model_filename, map_location=torch.device('cpu'))
        model.load_state_dict(state['model_state_dict'])
        initial_epoch = state['epoch'] + 1
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step = state['global_step']
        scheduler.load_state_dict(state['schedulaer_state_dict'])


    #tracking loss
    writer = SummaryWriter("results_train/my_experiment")
    counter = 0

    for epoch in range(initial_epoch, num_epochs):
        torch.cuda.empty_cache()
        model.train()
        batch_iterator = tqdm(train_dataloader, desc=f"Processing epoch {epoch:02d}")
        for batch in batch_iterator:
            modelInputToken = batch["noisy_TimeSeries"].to(device)                                #(Batch,seq_len) --> index shape
            modelInputInterpolationToken = batch["interpolation_noisy_TimeSeries"].to(device)          #(Batch,seq_len) --> index shape
            groundtruth_normalized = batch["groundTruth"].to(device)                            #(Batch,seq_len) --> float shape
            groundTruth_denormalized = batch["groundTruth_denormalized"].to(device)             #(Batch,seq_len) --> float shape
            div_term = batch["div_term"].to(device)                                             #(Batch) --> float shape
            min_value = batch["min_value"].to(device)                                           #(Batch) --> float shape
            noise_std = batch["noise_std"]
            modelInputDenormalized = batch["denormalized_noisy_TimeSeries"].to(device)
            mask = batch["mask"].to(device)                                                   #(Batch) --> float shape



            #apply model
            if(config["remove_parts"]):
                #train model with interpolation purpose
                encoder_output = model.encode(modelInputInterpolationToken, None)  #(Batch, seq_len) --> (Batch, seq_len, d_model)
            else:
                #train model without interpolation purpose
                encoder_output = model.encode(modelInputToken, None)          #(Batch, seq_len) --> (Batch, seq_len, d_model)

            proj_output = model.project(encoder_output)  # (Batch, seq_len, d_model) --> (Batch, n_spline_coeffs)

            # proj_output enthält jetzt die gelernten B-Spline Koeffizienten
            # Genau n_spline_coeffs Koeffizienten für die GESAMTE Zeitreihe
            spline_coeffs = proj_output  # (Batch, n_spline_coeffs)
            
            # Wende B-Spline-Interpolation an
            # Dies erzeugt eine glatte, kontinuierliche Rekonstruktion aus wenigen Koeffizienten
            reconstructed_scaled = model.interpolate(spline_coeffs)  # (Batch, seq_len)
            
            # MSE Loss auf NORMALISIERTEN Werten (numerisch stabiler!)
            # Werte liegen in [0,1] → verhindert Gradient Explosion und NaN
            loss = F.mse_loss(reconstructed_scaled, groundtruth_normalized)
            
            # Denormalisierung nur für Logging (nicht für Loss!)
            reconstructed_denorm = reconstructed_scaled * div_term.unsqueeze(-1) + min_value.unsqueeze(-1)  # (Batch, seq_len)
            
            # Kopien für Logging erstellen
            groundtruth_normalized_copy = groundtruth_normalized[0,:]         # groundTruth: normalized
            noise_copy = modelInputDenormalized[0,:]                 # noise: denormalized
            div_term_copy = div_term[0]                     # div_term: float
            min_value_copy = min_value[0]                   # min_value: float
            noise_std_copy = noise_std[0]                   # noise_std: float
            mask_copy = mask[0]                             # mask: float
            reconstructed_copy = reconstructed_denorm[0,:]  # prediction: denormalized float

            # Log the loss values
            writer.add_scalar('loss/mse_loss', loss.item(), counter)

            batch_iterator.set_postfix({
                "loss": f"{loss.item():6.3f}"
            })

            #backpropagate the loss
            loss.backward()


            #update the weights
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            global_step += 1
            counter += 1



        if epoch % 20 == 0:
            #store training results
            df = pd.DataFrame()
            df.loc[:,f"noise"] = (noise_copy).detach().cpu().numpy()                                                #denormalized
            df.loc[:,f"groundTruth"] = ((groundtruth_normalized_copy*div_term_copy)+min_value_copy).detach().cpu().numpy()   #denormalized
            df.loc[:,f"prediction"] = (reconstructed_copy).detach().cpu().numpy()                                   #denormalized
            df.loc[0,f"min_value"] = (min_value_copy).detach().cpu().numpy()                                        #float form
            df.loc[0,f"div_term"] = (div_term_copy).detach().cpu().numpy()                                          #float form
            df.loc[0,f"noise_std"] = (noise_std_copy).detach().cpu().numpy()                                        #float form
            df.loc[:,f"mask"] = (mask_copy).detach().cpu().numpy()                                                  #float form
            df.to_csv(f"results_train/train_epoch_{epoch}.csv", index=False)

            # Run validation at the end of every epoch
            run_validation_TimeSeries(model, val_dataloader, device, 4, config, epoch)
            
            #save the model at the end of every epoch
            model_filename = get_weights_file_path(config, f"{epoch:02d}")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "schedulaer_state_dict": scheduler.state_dict(),
                "global_step": global_step
            }, model_filename)
   

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    config = get_config()
    train_model_TimeSeries_paper(config)