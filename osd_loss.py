import torch

def calc_single_osd(df_latents, bin_values, sus_anchor, res_anchor, d_target, temperature=0.5):
    coords = torch.nan_to_num(df_latents, nan=0.0)

    line_vec = res_anchor - sus_anchor
    line_len_sq = torch.sum(line_vec ** 2) + 1e-8

    relative_pos = coords - sus_anchor
    dot_prod = torch.sum(relative_pos * line_vec, dim=1)
    projected_scores = dot_prod / torch.sqrt(line_len_sq)

    # replaces compute_osd function
    unique_bins = torch.unique(bin_values).sort()[0]
    bin_means = torch.stack([projected_scores[bin_values == b].mean() for b in unique_bins])

    vx = (bin_means - torch.mean(bin_means))
    vy = (unique_bins - torch.mean(unique_bins)).to(vx.device)

    rho_est = torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2)) * torch.sqrt(torch.sum(vy ** 2)) + 1e-8)

    # Calculate differentiable version of Somers' D
    # diff = bin_means[1:] - bin_means[:-1]
    # somers_est = torch.tanh(diff).mean()

    # Modifying to calculate somer's est using pairwise differences rather than differences between means 
    soft_d_list = []
    for i in range(len(unique_bins) - 1):
        low_vals = projected_scores[bin_values == unique_bins[i]]
        high_vals = projected_scores[bin_values == unique_bins[i + 1]]
        pairwise_diff = high_vals[:, None] - low_vals[None, :]
        soft_auc = torch.sigmoid(pairwise_diff / temperature).mean()
        soft_d = 2.0 * soft_auc - 1.0
        soft_d_list.append(soft_d)
    somers_est = torch.stack(soft_d_list).mean()

    # osd_val = rho_est * somers_est
    
    overlap_loss = (somers_est - d_target) **  2
    corr_loss = 1 - rho_est

    return overlap_loss, corr_loss, projected_scores