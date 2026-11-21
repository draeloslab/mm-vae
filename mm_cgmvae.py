# this file will have the model architecture for the MoE mmVAE model 
# from __future__ import print_function
import torch.distributions as dist
from VAE_model_architectures import*
from utils import*
import torch.nn.functional as F
from latent_regularizer import*

class MM_CGMVAE(nn.Module):
    def __init__(self, input_dim, H1, H2, H3, latent_dim, scales, num_classes, gmm_centers, gmm_std, ks_weight, cv_weight):
        super(MM_CGMVAE, self).__init__()
        
        ## add parameter initializations in main class
        self.M = len(input_dim)
        vae_list = []
        for m in range(self.M):
            vae_list.append(Autoencoder_CGMVAE(input_dim[m], input_dim[m], H1[m], H2[m], H3[m], latent_dim, num_classes))
        self.vaes = nn.ModuleList(vae_list)

        for i, vae in enumerate(self.vaes):
            vae.like_scale = scales[i]

        # self.vae1 = Autoencoder_CGMVAE(input_dim1, input_dim1, H1_1, H2_1, H3_1, latent_dim, num_classes)
        # self.vae2 = Autoencoder_CGMVAE(input_dim2, input_dim2, H1_2, H2_2, H3_2, latent_dim, num_classes)
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        #self.vaes = nn.ModuleList([self.vae1, self.vae2])
        self.scaling = scales
        self.latent_dim = latent_dim

        # gaussian mixture parameters 
        self.gmm_centers = gmm_centers
        self.gmm_std = gmm_std
        self.ks_weight = ks_weight
        self.cv_weight = cv_weight 

        # # add scaling factors for calculating combined loss across the two modalities 
        # self.vae1.like_scale = scale1
        # self.vae2.like_scale = scale2
    
    def forward(self, x, y, cfm):
        # forward pass through joint encoder distributions 
        # qz_xs stores posteriors qz_x for each modality 
        qz_xs = []
        # zss stores the latent samples taken from each modality (num samples x batch size)
        zss = []
        ys = []
        # px_zs computes the cross-modal likelihood matrix. 
        # ex. cross modal elements are computed by taking samples from one encoder and using the other modalities decoder
        px_zs = [[None for num in range(self.M)] for num in range(self.M)]

        for m, vae in enumerate(self.vaes):
            # qz_x is the posterior distribution 
            # px_z is the self-reconstruction likelihood (diagonal of px_zs)
            # zs is the latent samples 
            #print(y[m].shape)
            qz_x, px_z, zs = vae(x[m], y, cfm) 
            qz_xs.append(qz_x)
            zss.append(zs)
            ys.append(y)
            px_zs[m][m] = px_z
        
        # cross-modal decoding 
        for e, zs in enumerate(zss):
            for d, vae in enumerate(self.vaes):
                if e != d:
                    mean, scale = vae.decode(zs, y)
                    px_zs[e][d] = vae.px_z(mean, scale)
        
        return qz_xs, zss, px_zs
    
    #def moe_elbo_cgmvae_loss(self, x_data, y_data, beta, gmm_centers, gmm_std, ks_weight, cv_weight, K=1):
    def moe_elbo_cgmvae_loss(self, x_data, y_data, cfm, layer1_data, strain_col, residual_col):

        qz_xs, zss, px_zs = self.forward(x_data, y_data, cfm)

        encoder_loss = 0.0
        kls = []
        lpx_zs = []
        lpxz_ind = []

        mse_loss = []
        mse_cfm_loss = []

        bin_means = []

        for encoder in range(self.M):
            z_r = zss[encoder]

            ks_loss = mean_squared_kolmogorov_smirnov_distance_gmm_broadcasting(z_r, self.gmm_centers[encoder], self.gmm_std)
            cv_loss = mean_squared_covariance_gmm(z_r, self.gmm_centers[encoder], self.gmm_std)
            kl_loss = self.ks_weight[encoder] * ks_loss + self.cv_weight[encoder] * cv_loss

            # track bin means for epoch 
            bin_means.append(torch.stack([z_r[y_data == label].mean(dim=0) for label in torch.unique(y_data)]).detach().cpu().numpy())
            
            recon_loss = 0.0
            for m in range(self.M):
                criterion_mse = nn.MSELoss(reduction='none')
                rec_data_loss = criterion_mse(px_zs[encoder][m].loc, layer1_data[m])
                scale = self.vaes[m].like_scale
                loss_count = rec_data_loss.mean(dim=0)[0:-1].mean()
                loss_cfm = rec_data_loss.mean(dim=0)[-1]
                mse_loss.append(loss_count.detach().cpu().numpy())
                mse_cfm_loss.append(loss_cfm.detach().cpu().numpy())

                total_recon = loss_count + loss_cfm
                recon_loss += total_recon * scale
                lpxz_ind.append(total_recon.detach().cpu().numpy() * scale)
            
            encoder_loss += recon_loss / self.M + kl_loss
            kls.append(kl_loss.detach().cpu().numpy())
            lpx_zs.append(np.mean(recon_loss.detach().cpu().numpy()))

            proj, osd = get_osd_from_latents_torch(zss, y_data.detach().cpu().numpy(), residual_col, strain_col, self.latent_dim)

        return encoder_loss / self.M, lpx_zs, kls, lpxz_ind, mse_loss, mse_cfm_loss, osd.detach().cpu().numpy(), bin_means

    def moe_elbo_cgmvae_loss_train_osd(self, x_data, y_data, cfm, layer1_data, strain_col, residual_col, d_target, temperature):
        qz_xs, zss, px_zs = self.forward(x_data, y_data, cfm)

        encoder_loss = 0.0
        kls = []
        lpx_zs = []
        lpxz_ind = []

        mse_loss = []
        mse_cfm_loss = []

        osd_enc = []

        bin_means = []
        for encoder in range(self.M):
            z_r = zss[encoder]

            ks_loss = mean_squared_kolmogorov_smirnov_distance_gmm_broadcasting(z_r, self.gmm_centers[encoder], self.gmm_std)
            cv_loss = mean_squared_covariance_gmm(z_r, self.gmm_centers[encoder], self.gmm_std)
            kl_loss = self.ks_weight[encoder] * ks_loss + self.cv_weight[encoder] * cv_loss

            # track bin means for epoch 
            bin_means.append(torch.stack([z_r[y_data == label].mean(dim=0) for label in torch.unique(y_data)]).detach().cpu().numpy())
            
            recon_loss = 0.0
            for m in range(self.M):
                criterion_mse = nn.MSELoss(reduction='none')
                #pd.DataFrame(px_zs[encoder][m].loc.detach().cpu().numpy()).to_csv('/home/rachel/Desktop/mm-vae results/multiregion_adbxd_cr_figureResults/multiregion_samecenters_seed10_trainosd50/END_TRAIN_RECON.csv.', index=False)
                rec_data_loss = criterion_mse(px_zs[encoder][m].loc, layer1_data[m])
                scale = self.vaes[m].like_scale
                loss_count = rec_data_loss.mean(dim=0)[0:-1].mean()
                loss_cfm = rec_data_loss.mean(dim=0)[-1]
                mse_loss.append(loss_count.detach().cpu().numpy())
                mse_cfm_loss.append(loss_cfm.detach().cpu().numpy())

                total_recon = loss_count + loss_cfm
                recon_loss += total_recon * scale
                lpxz_ind.append(total_recon.detach().cpu().numpy() * scale)

            encoder_loss += recon_loss / self.M + kl_loss 
            kls.append(kl_loss.detach().cpu().numpy())
            lpx_zs.append(np.mean(recon_loss.detach().cpu().numpy()))
        
            #proj, osd = get_osd_from_latents_torch(zss, y_data.detach().cpu().numpy(), residual_col, strain_col, self.latent_dim)
            proj, overlap, corr = get_osd_from_latents_torch_new(zss, y_data.detach().cpu().numpy(), cfm.detach().cpu().numpy(), residual_col, strain_col, d_target, temperature, state='train')
        #return encoder_loss / self.M + ((1-osd) * 50), lpx_zs, kls, lpxz_ind, mse_loss, mse_cfm_loss, osd.detach().cpu().numpy(), bin_means
        return encoder_loss / self.M + overlap * 50 + corr * 50, lpx_zs, kls, lpxz_ind, mse_loss, mse_cfm_loss, overlap.detach().cpu().numpy(), corr.detach().cpu().numpy(), bin_means
        #return ((1-osd) * 20000), lpx_zs, kls, lpxz_ind, mse_loss, mse_cfm_loss, osd
    
    def reconstruct(self, data, output_path, epoch, dataset_abbrev, meta):
        device = next(self.parameters()).device
        df1_layer1 = data[0][0].to(device)
        df2_layer1 = data[1][0].to(device)
        x1 = data[0][1].to(device)
        x2 = data[1][1].to(device)
        y = data[0][2].to(device)
        cfm = data[0][3].to(device)
        residual_col = data[2] 
        strain_col = data[3]
        input_data = [x1, x2]
        input_layers = [df1_layer1, df2_layer1]
        reconstruction_loss = {}
        mse_loss = {}
        mse_cfm_loss = {}
        zss = []
        encoder_col = []
        for i, vae in enumerate(self.vaes):
            mu, std, z, y, cfm = vae.encode(input_data[i], y, cfm)
            zss.append(z)
            encoder_col.append(np.repeat(dataset_abbrev[i], z.shape[0]))
            #proj, osd = get_osd_from_latents_torch([z], y, residual_col, strain_col, z.shape[1])
            # single_proj = pd.DataFrame(proj.detach().cpu().numpy(), columns = ['value', 'bin'])
            # single_proj['encoder'] = np.repeat(dataset_abbrev[i], single_proj.shape[0])
            # single_proj['osd'] = np.repeat(osd.detach().cpu().numpy(), single_proj.shape[0])
            # single_proj.to_csv(os.path.join(output_path, f'phenotypic_projection_epoch{epoch}_vae{dataset_abbrev[i]}.csv'), index=False)
            latent_vectors = z.detach().cpu().numpy()
            latent_space = pd.DataFrame(latent_vectors, columns=[f'LV{i+1}' for i in range(latent_vectors.shape[1])])
            # else:
            #     latent_space['Label'] = data[i][1] # for DO 
            #     latent_space['Diet'] =  data[i][2] # for DO
            #     latent_space['MouseID'] = data[i][3] # for DO
            latent_space['bin'] = y.detach().cpu().numpy()
            latent_space['cfm'] = cfm.detach().cpu().numpy()
            latent_space['encoder'] = np.repeat(dataset_abbrev[i], latent_space.shape[0])
            for col_name, values in meta.items():
                latent_space[col_name] = values
            latent_space.to_csv(os.path.join(output_path, f'latent_variables_epoch{epoch}_vae{dataset_abbrev[i]}.csv'), index=False)
            print(f'Encoded features from {dataset_abbrev[i]} encoder saved')
            for o, vae_out in enumerate(self.vaes): 
                mean, scale = vae_out.decode(z, y)
                px_z = vae_out.px_z(mean, scale)
                log_likelihood = px_z.log_prob(input_layers[o]).sum(dim=-1).mean()
                reconstruction_loss[f'recon{dataset_abbrev[o]}_from_{dataset_abbrev[i]}'] = -log_likelihood.item()
                criterion_mse = nn.MSELoss(reduction='none')
                overall_mse = criterion_mse(mean, input_layers[o])
                mse_loss[f'recon{dataset_abbrev[o]}_from_{dataset_abbrev[i]}'] = overall_mse.mean(dim=0)[0:-1].mean().detach().cpu().numpy()
                mse_cfm_loss[f'recon{dataset_abbrev[o]}_from_{dataset_abbrev[i]}'] = overall_mse.mean(dim=0)[-1].mean().detach().cpu().numpy()
                recon = mean.detach().cpu().numpy()
                recon_df = pd.DataFrame(recon)
                recon_df['bin'] = y.detach().cpu().numpy()
                recon_df['cfm'] = cfm.detach().cpu().numpy()
                recon_df.to_csv(os.path.join(output_path, f'recon{dataset_abbrev[o]}_epoch{epoch}_vae{dataset_abbrev[i]}.csv'), index=False)
                print(f'Reconstructed {dataset_abbrev[o]} data from {dataset_abbrev[i]} encoder saved')
        proj, osd = get_osd_from_latents_torch(zss, y, residual_col, strain_col, zss[0].shape[1])
        all_proj = pd.DataFrame(proj.detach().cpu().numpy(), columns = ['value', 'bin'])
        all_proj['encoder'] = np.concatenate(encoder_col, axis=0)
        all_proj['overall_osd'] = np.repeat(osd.detach().cpu().numpy(), all_proj.shape[0])
        osd_across_proj = []
        for i, encoder in enumerate(dataset_abbrev):
            half = int(all_proj.shape[0] / 2)
            if i == 0:
                osd = calc_osd_diff(proj[:half, 0], proj[:half, 1])
            else: 
                osd = calc_osd_diff(proj[half:, 0], proj[half:, 1])
            osd_across_proj.append(np.repeat(osd.detach().cpu().numpy(), half))
        all_proj['encoder_osd'] = np.concatenate(osd_across_proj, axis=0)
        all_proj.to_csv(os.path.join(output_path, f'phenotypic_projection_epoch{epoch}.csv'), index=False)
        mse_series = pd.Series(mse_loss, name='mse_loss')
        mse_cfm_series = pd.Series(mse_cfm_loss, name='mse_cfm_loss')
        llik_series = pd.Series(reconstruction_loss, name='loglik_loss')
        recon_eval_df = pd.concat([mse_series, mse_cfm_series, llik_series], axis=1)
        recon_eval_df.index.name = 'encoder/decoder'
        recon_eval_df = recon_eval_df.reset_index()
        recon_eval_df.to_csv(os.path.join(output_path, f'reconstruction_metrics_epoch{epoch}.csv'), index=False)

    def get_latent_space(self, data, dataset_abbrev, meta):
        device = next(self.parameters()).device
        df1_layer1 = data[0][0].to(device)
        df2_layer1 = data[1][0].to(device)
        x1 = data[0][1].to(device)
        x2 = data[1][1].to(device)
        pair_id = np.arange(1, x1.shape[0] + 1)
        y = data[0][2].to(device)
        cfm = data[0][3].to(device)
        input_data = [x1, x2]
        input_layers = [df1_layer1, df2_layer1]
        full_latent_space = []
        for i, vae in enumerate(self.vaes):
            mu, std, z, y, cfm = vae.encode(input_data[i], y, cfm)
            latent_vectors = z.detach().cpu().numpy()
            latent_space = pd.DataFrame(latent_vectors, columns=[f'LV{i+1}' for i in range(latent_vectors.shape[1])])
            latent_space['bin'] = y.detach().cpu().numpy()
            latent_space['cfm'] = cfm.detach().cpu().numpy()
            latent_space['encoder'] = np.repeat(dataset_abbrev[i], latent_space.shape[0])
            latent_space['pair'] = pair_id
            latent_space['14-6-residual'] = data[2].detach().cpu().numpy()
            latent_space['strain'] = data[3]
            # for col_name, values in meta.items():
            #     latent_space[col_name] = values
            full_latent_space.append(latent_space)
        return pd.concat(full_latent_space, ignore_index=True)

