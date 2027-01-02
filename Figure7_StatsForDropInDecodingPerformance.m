%% init
clear
clc
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))
disp('init done')

%% B3 arrow

clear
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
cd(root_path)
%load session_data_B3_Hand
load session_data_B3
load('ECOG_Grid_8596_000067_B3.mat')
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
imaging_B3_waves;
num_targets=7;
close all
load B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2
bad_ch=[];

%%%% GET THE ACTUAL TEST STATISTIC
stat=[];
iterations=5;
for iter = 1:5
    fprintf('Processing  loop %d \n',iter)

    % random duration matching
    condn_data_wave_og = get_condn_data_wave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);


    % 5 fold CV random split of trials
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave_og, iterations);
    acc_wave = squeeze(mean(acc_wave,1));

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave_og, iterations);
    acc_nonwave = squeeze(mean(acc_nonwave,1));

    % average results from CV
    stat(iter) = mean(diag(acc_nonwave)) - mean(diag(acc_wave))

    % store
    save TrueStatistic_boot_main_Participant_B3_New stat -v7.3

end

mean(stat)*100


%%%%% GET THE NULL DISTRIBUTION - 30 SAMPLES AND THEN GENERATE GAUSSIAN
%%%%% to obtain pval
condn_data_wave_og_main = get_condn_data_wave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
condn_data_nonwave_og_main = get_condn_data_nonwave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
boot_main=[];
iterations = 5;
for iter = 20:30    
    % shuffling indices
    labels = rand(length(condn_data_wave_og_main),1);
    labels(labels<=0.5) = 0;
    labels(labels~=0) = 1;    
    boot=[];
    for inner_loop = 1:5
        fprintf('Processing inner loop %d of overall iterations %d\n',inner_loop,iter)

        % random duration matching
        condn_data_wave_og = get_condn_data_wave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
        condn_data_nonwave_og = get_condn_data_nonwave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);

        % enforce label swapping
        condn_data_wave=[];
        condn_data_nonwave=[];
        for i=1:length(labels)
            if labels(i)>=0.5 % flip labels              
                tmp_wave = condn_data_wave_og(i).neural ;
                tmp_nonwave = condn_data_nonwave_og(i).neural ;
                condn_data_wave(i).neural  = tmp_nonwave;
                condn_data_nonwave(i).neural  = tmp_wave;
                condn_data_wave(i).targetID = condn_data_wave_og(i).targetID;
                condn_data_nonwave(i).targetID = condn_data_nonwave_og(i).targetID;
            else
                condn_data_wave(i).neural = condn_data_wave_og(i).neural;
                condn_data_wave(i).targetID = condn_data_wave_og(i).targetID;
                condn_data_nonwave(i).neural = condn_data_nonwave_og(i).neural;
                condn_data_nonwave(i).targetID = condn_data_nonwave_og(i).targetID;
            end
        end

        % 5 fold CV random split of trials
        [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
            bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
            accuracy_imagined_data(condn_data_wave, iterations);
        acc_wave = squeeze(mean(acc_wave,1));

        [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
            bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
            accuracy_imagined_data(condn_data_nonwave, iterations);
        acc_nonwave = squeeze(mean(acc_nonwave,1));

        % average results from CV
        boot(inner_loop) = mean(diag(acc_nonwave)) - mean(diag(acc_wave));
        boot*100

        % store
        save boot_stats_main_Participant_B3_New boot_main boot -v7.3
    end
    boot_main(iter) = mean(boot);
    save boot_stats_main_Participant_B3_New boot_main boot -v7.3    
end

null_dist = boot_main(:);
mu_null = mean(null_dist);
sd_null = std(null_dist);
% Fit Gaussian distribution
pd = fitdist(null_dist, 'Normal');
% Generate Gaussian probability density
x = linspace(mu_null - 5*sd_null, ...
    mu_null + 5*sd_null, 1000);
y = pdf(pd, x);
figure;
histogram(null_dist, 10,'Normalization', 'pdf');
hold on;
plot(x, y, 'k', 'LineWidth', 2);
xlabel('Difference in HG decoding accuracy');
ylabel('Probability density');
box off;

%%% pval
% True observed statistic
true_stat = mean(stat(:));
% Z-score relative to null distribution
z = (true_stat - mu_null) / sd_null;
% One-sided p-value (wave < nonwave)
p_gauss = normcdf(true_stat, mu_null, sd_null, 'upper');
% Two-sided p-value
p_gauss_two = 2 * normcdf(-abs(z));
% Display results
fprintf('True statistic: %.4f\n', true_stat);
fprintf('Null mean: %.4f\n', mu_null);
fprintf('Null SD: %.4f\n', sd_null);
fprintf('Z-score: %.4f\n', z);
fprintf('One-sided p: %.6g\n', p_gauss);
fprintf('Two-sided p: %.6g\n', p_gauss_two);

N = length(null_dist);
obs = mean(stat);
t = (obs - mu_null)/(sd_null*sqrt(1 + 1/N));
p_t = tcdf(t,N-1);
p_t_two = 2*tcdf(-abs(t),N-1);
fprintf('Two-sided p from t-test: %.6g\n', p_t_two );

figure;
histogram(null_dist, 10, ...
    'Normalization', 'pdf', ...
    'FaceColor', [0.7 0.7 0.7], ...
    'EdgeColor', 'none');
hold on;
x = linspace(min([null_dist; true_stat]) - sd_null, ...
    max([null_dist; true_stat]) + sd_null, 1000);
plot(x, normpdf(x, mu_null, sd_null), ...
    'k', 'LineWidth', 2);
xline(true_stat, 'r', 'LineWidth', 2);
xline(mu_null, '--k');
xlabel('Wave - nonwave decoding accuracy');
ylabel('Probability density');
title(sprintf('Gaussian p = %.4g', p_gauss));
set(gca, 'FontName', 'Arial', 'FontSize', 12);
box off;

figure;
qqplot(null_dist);
[h, p_normality] = lillietest(null_dist);
skewness(null_dist)
kurtosis(null_dist)

%% B1 arrow

clear
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/';
cd(root_path)
load('ECOG_Grid_8596_000067_B3.mat')
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
imaging_B3_waves;
num_targets=7;
close all
load B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2
%load B1_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_0_new
bad_ch = [64	69	93	125	134	141	169	175	215	223	227	233	236	243];

%%%% GET THE ACTUAL TEST STATISTIC
stat=[];
iterations=5;
for iter = 1:5
    fprintf('Processing  loop %d \n',iter)

    % random duration matching
    condn_data_wave_og = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);


    % 5 fold CV random split of trials
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave_og, iterations);
    acc_wave = squeeze(mean(acc_wave,1));

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave_og, iterations);
    acc_nonwave = squeeze(mean(acc_nonwave,1));

    % average results from CV
    stat(iter) = mean(diag(acc_nonwave)) - mean(diag(acc_wave))

    % store
    save TrueStatistic_boot_main_Participant_B1_New stat -v7.3

end

mean(stat)*100

%save TrueStatistic_boot_main_Participant_B1_New_bkup stat -v7.3

%%%%% GET THE NULL DISTRIBUTION - 30 SAMPLES AND THEN GENERATE GAUSSIAN
%%%%% to obtain pval
condn_data_wave_og_main = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
condn_data_nonwave_og_main = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
boot_main=[];
iterations = 5;
for iter = 24:30    
    % shuffling indices
    labels = rand(length(condn_data_wave_og_main),1);
    labels(labels<=0.5) = 0;
    labels(labels~=0) = 1;    
    boot=[];
    for inner_loop = 1:5
        fprintf('Processing inner loop %d of overall iterations %d\n',inner_loop,iter)

        % random duration matching
        condn_data_wave_og = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
        condn_data_nonwave_og = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);

        % enforce label swapping
        condn_data_wave=[];
        condn_data_nonwave=[];
        for i=1:length(labels)
            if labels(i)>=0.5 % flip labels              
                tmp_wave = condn_data_wave_og(i).neural ;
                tmp_nonwave = condn_data_nonwave_og(i).neural ;
                condn_data_wave(i).neural  = tmp_nonwave;
                condn_data_nonwave(i).neural  = tmp_wave;
                condn_data_wave(i).targetID = condn_data_wave_og(i).targetID;
                condn_data_nonwave(i).targetID = condn_data_nonwave_og(i).targetID;
            else
                condn_data_wave(i).neural = condn_data_wave_og(i).neural;
                condn_data_wave(i).targetID = condn_data_wave_og(i).targetID;
                condn_data_nonwave(i).neural = condn_data_nonwave_og(i).neural;
                condn_data_nonwave(i).targetID = condn_data_nonwave_og(i).targetID;
            end
        end

        % 5 fold CV random split of trials
        [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
            bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
            accuracy_imagined_data(condn_data_wave, iterations);
        acc_wave = squeeze(mean(acc_wave,1));

        [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
            bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
            accuracy_imagined_data(condn_data_nonwave, iterations);
        acc_nonwave = squeeze(mean(acc_nonwave,1));

        % average results from CV
        boot(inner_loop) = mean(diag(acc_nonwave)) - mean(diag(acc_wave));
        boot*100

        % store
        save boot_stats_main_Participant_B1_New boot_main boot -v7.3
    end
    boot_main(iter) = mean(boot);
    save boot_stats_main_Participant_B1_New boot_main boot -v7.3    
end


null_dist = boot_main(:);
mu_null = mean(null_dist);
sd_null = std(null_dist);
% Fit Gaussian distribution
pd = fitdist(null_dist, 'Normal');
% Generate Gaussian probability density
x = linspace(mu_null - 5*sd_null, ...
    mu_null + 5*sd_null, 1000);
y = pdf(pd, x);
figure;
histogram(null_dist, 10,'Normalization', 'pdf');
hold on;
plot(x, y, 'k', 'LineWidth', 2);
xlabel('Difference in HG decoding accuracy');
ylabel('Probability density');
box off;
vline(mean(stat))

%%% pval
% True observed statistic
true_stat = mean(stat(:));
% Z-score relative to null distribution
z = (true_stat - mu_null) / sd_null;
% One-sided p-value (wave < nonwave)
p_gauss = normcdf(true_stat, mu_null, sd_null, 'upper');
% Two-sided p-value
p_gauss_two = 2 * normcdf(-abs(z));
% Display results
fprintf('True statistic: %.4f\n', true_stat);
fprintf('Null mean: %.4f\n', mu_null);
fprintf('Null SD: %.4f\n', sd_null);
fprintf('Z-score: %.4f\n', z);
fprintf('One-sided p: %.6g\n', p_gauss);
fprintf('Two-sided p: %.6g\n', p_gauss_two);

N = length(null_dist);
obs = mean(stat);
t = (obs - mu_null)/(sd_null*sqrt(1 + 1/N));
p_t = tcdf(t,N-1);
p_t_two = 2*tcdf(-abs(t),N-1);
fprintf('Two-sided p from t-test: %.6g\n', p_t_two );

figure;
histogram(null_dist, 10, ...
    'Normalization', 'pdf', ...
    'FaceColor', [0.7 0.7 0.7], ...
    'EdgeColor', 'none');
hold on;
x = linspace(min([null_dist; true_stat]) - sd_null, ...
    max([null_dist; true_stat]) + sd_null, 1000);
plot(x, normpdf(x, mu_null, sd_null), ...
    'k', 'LineWidth', 2);
xline(true_stat, 'r', 'LineWidth', 2);
xline(mu_null, '--k');
xlabel('Wave - nonwave decoding accuracy');
ylabel('Probability density');
title(sprintf('Gaussian p = %.4g', p_gauss));
set(gca, 'FontName', 'Arial', 'FontSize', 12);
box off;

figure;
qqplot(null_dist);
[h, p_normality] = lillietest(null_dist);
skewness(null_dist)
kurtosis(null_dist)

%% B6 arrow
%%% IMPORTANT, DONT DO SMOOTHING HERE
clear
root_path='/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6';
cd(root_path)
load('ECOG_Grid_8596_000067_B3.mat')
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
imaging_B3_waves;
num_targets=7;
close all
load B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData
%load B6_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_0_new
bad_ch = [ 15    24    78   100   103   107   143   146   155   185   253];

stats_cl_hg_days = stats_cl_hg_days(1:end-1);
stats_cl_days = stats_cl_days(1:end-1);

%%%% GET THE ACTUAL TEST STATISTIC
stat=[];
iterations=3;
for iter = 1:5
    fprintf('Processing  loop %d \n',iter)

    % random duration matching
    condn_data_wave_og = get_condn_data_wave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);


    % 5 fold CV random split of trials
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave_og, iterations);
    acc_wave = squeeze(mean(acc_wave,1));

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave_og, iterations);
    acc_nonwave = squeeze(mean(acc_nonwave,1));

    % average results from CV
    stat(iter) = mean(diag(acc_nonwave)) - mean(diag(acc_wave))

    % store
    save TrueStatistic_boot_main_Participant_B6_New stat -v7.3

end

mean(stat)*100

%save TrueStatistic_boot_main_Participant_B6_New_bkup stat -v7.3

%%%%% GET THE NULL DISTRIBUTION - 30 SAMPLES AND THEN GENERATE GAUSSIAN
%%%%% to obtain pval
condn_data_wave_og_main = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
condn_data_nonwave_og_main = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
boot_main=[];
iterations = 3;
for iter = 1:30    
    % shuffling indices
    labels = rand(length(condn_data_wave_og_main),1);
    labels(labels<=0.5) = 0;
    labels(labels~=0) = 1;    
    boot=[];
    for inner_loop = 1:5
        fprintf('Processing inner loop %d of overall iterations %d\n',inner_loop,iter)

        % random duration matching
        condn_data_wave_og = get_condn_data_wave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
        condn_data_nonwave_og = get_condn_data_nonwave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);

        % enforce label swapping
        condn_data_wave=[];
        condn_data_nonwave=[];
        for i=1:length(labels)
            if labels(i)>=0.5 % flip labels              
                tmp_wave = condn_data_wave_og(i).neural ;
                tmp_nonwave = condn_data_nonwave_og(i).neural ;
                condn_data_wave(i).neural  = tmp_nonwave;
                condn_data_nonwave(i).neural  = tmp_wave;
                condn_data_wave(i).targetID = condn_data_wave_og(i).targetID;
                condn_data_nonwave(i).targetID = condn_data_nonwave_og(i).targetID;
            else
                condn_data_wave(i).neural = condn_data_wave_og(i).neural;
                condn_data_wave(i).targetID = condn_data_wave_og(i).targetID;
                condn_data_nonwave(i).neural = condn_data_nonwave_og(i).neural;
                condn_data_nonwave(i).targetID = condn_data_nonwave_og(i).targetID;
            end
        end

        % 5 fold CV random split of trials
        [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
            bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
            accuracy_imagined_data(condn_data_wave, iterations);
        acc_wave = squeeze(mean(acc_wave,1));

        [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
            bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
            accuracy_imagined_data(condn_data_nonwave, iterations);
        acc_nonwave = squeeze(mean(acc_nonwave,1));

        % average results from CV
        boot(inner_loop) = mean(diag(acc_nonwave)) - mean(diag(acc_wave));
        boot*100

        % store
        save boot_stats_main_Participant_B6_New boot_main boot -v7.3
    end
    boot_main(iter) = mean(boot);
    save boot_stats_main_Participant_B6_New boot_main boot -v7.3    
end


null_dist = boot_main(:);
mu_null = mean(null_dist);
sd_null = std(null_dist);
% Fit Gaussian distribution
pd = fitdist(null_dist, 'Normal');
% Generate Gaussian probability density
x = linspace(mu_null - 5*sd_null, ...
    mu_null + 5*sd_null, 1000);
y = pdf(pd, x);
figure;
histogram(null_dist, 10,'Normalization', 'pdf');
hold on;
plot(x, y, 'k', 'LineWidth', 2);
xlabel('Difference in HG decoding accuracy');
ylabel('Probability density');
box off;
vline(mean(stat))

%%% pval
% True observed statistic
true_stat = mean(stat(:));
% Z-score relative to null distribution
z = (true_stat - mu_null) / sd_null;
% One-sided p-value (wave < nonwave)
p_gauss = normcdf(true_stat, mu_null, sd_null, 'upper');
% Two-sided p-value
p_gauss_two = 2 * normcdf(-abs(z));
% Display results
fprintf('True statistic: %.4f\n', true_stat);
fprintf('Null mean: %.4f\n', mu_null);
fprintf('Null SD: %.4f\n', sd_null);
fprintf('Z-score: %.4f\n', z);
fprintf('One-sided p: %.6g\n', p_gauss);
fprintf('Two-sided p: %.6g\n', p_gauss_two);

N = length(null_dist);
obs = mean(stat);
t = (obs - mu_null)/(sd_null*sqrt(1 + 1/N));
p_t = tcdf(t,N-1);
p_t_two = 2*tcdf(-abs(t),N-1);
fprintf('Two-sided p from t-test: %.6g\n', p_t_two );

figure;
histogram(null_dist, 10, ...
    'Normalization', 'pdf', ...
    'FaceColor', [0.7 0.7 0.7], ...
    'EdgeColor', 'none');
hold on;
x = linspace(min([null_dist; true_stat]) - sd_null, ...
    max([null_dist; true_stat]) + sd_null, 1000);
plot(x, normpdf(x, mu_null, sd_null), ...
    'k', 'LineWidth', 2);
xline(true_stat, 'r', 'LineWidth', 2);
xline(mu_null, '--k');
xlabel('Wave - nonwave decoding accuracy');
ylabel('Probability density');
title(sprintf('Gaussian p = %.4g', p_gauss));
set(gca, 'FontName', 'Arial', 'FontSize', 12);
box off;

figure;
qqplot(null_dist);
[h, p_normality] = lillietest(null_dist);
skewness(null_dist)
kurtosis(null_dist)



