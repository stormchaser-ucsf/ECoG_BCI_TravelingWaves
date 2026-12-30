% for different wave detection thresholds, prepreocess ecog data then train
% models and evaluate performance for wave and non waves

%% init

clear
clc


if ispc
    addpath(genpath('C:\Users\nikic\Documents\GitHub\ECoG_BCI_TravelingWaves'))
    addpath(genpath('C:\Users\nikic\Documents\GitHub\ECoG_BCI_HighDim'))
else

    addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
    addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))
    cd('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves')
end

parallel_check

%% B1 arrow

clear;
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/';
cd(root_path)
load('ECOG_Grid_8596_000067_B3.mat')
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))

% was earlier 7 to 9
d1 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',1e3); % center freq is 8.5
d2 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',50);
% d1 = designfilt('bandpassiir','FilterOrder',4, ...
%     'HalfPowerFrequency1',0.5,'HalfPowerFrequency2',4, ...
%     'SampleRate',1e3);
% d2 = designfilt('bandpassiir','FilterOrder',4, ...
%     'HalfPowerFrequency1',0.5,'HalfPowerFrequency2',4, ...
%     'SampleRate',50);
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',1e3); % center freq is 110
hilbert_flag=1;
imaging_B3_waves;
folders={'20240515', '20240517', '20240614', ...
    '20240619', '20240621', '20240626',...
    '20240710','20240712','20240731'};
num_targets=7;
close all

%%%%% z>pt5 or z>1
%get the data
zthresh=0;
filename = run_preprocess_code_B1(zthresh,folders,pwd,root_path,d2,ecog_grid,grid_layout,...
    elecmatrix,bpFilt,d1);
disp(filename)
load(filename)

%run the decoding pipeline
% B1
bad_ch = [64	69	93	125	134	141	169	175	215	223	227	233	236	243];

if zthresh==0
    output_filename = 'B1_Decoding_hG_Res_Waves_Zthresh_0.mat';
elseif zthresh==0.5
    output_filename = 'B1_Decoding_hG_Res_Waves_Zthresh_pt5.mat';
elseif zthresh==1
    output_filename = 'B1_Decoding_hG_Res_Waves_Zthresh_1.mat';
end

res_overall=[];
acc_wave_overall=[];
acc_nonwave_overall=[];
for iter=1:5

    % 1 random duration matching
    condn_data_wave_og = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);

    % n CV random split of trials
    iterations=10;
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave_og, iterations);

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave_og, iterations);

    res=[];
    for i=1:size(acc_nonwave,1)
        tmp=squeeze((acc_nonwave(i,:,:)));
        tmp1=squeeze((acc_wave(i,:,:)));
        res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
    end
    [mean(res)   mean((res(:,2) - res(:,1))./res(:,1))]

    res_overall = cat(3,res_overall,res);
    acc_wave_overall = cat(3,acc_wave_overall,squeeze(mean(acc_wave,1)));
    acc_nonwave_overall = cat(3,acc_nonwave_overall,squeeze(mean(acc_nonwave,1)));
    save(output_filename,'res_overall','acc_wave_overall','acc_nonwave_overall')

end

load('B1_Decoding_hG_Res_Waves_Zthresh_0.mat')
res=squeeze(mean(res_overall,3));
mean(res(:,2) - res(:,1))
[mean(res)   mean((res(:,2) - res(:,1))./res(:,1))]

%% B6 arrow

clear;
root_path='/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6';
cd(root_path)
load('ECOG_Grid_8596_000067_B3.mat')
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))

d1 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',1e3); % center freq is 8.5
d2 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',50);
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',1e3); % center freq is 110
hilbert_flag=1;
imaging_B3_waves;
folders = {'20250530','20250610','20250624','20250703','20250708','20250717',...
        '20250917','20250924','20251203','20251204','20251210','20260116'};
num_targets=7;
close all

%%%%% z>pt5 or z>1
%get the data
zthresh=0;
filename = run_preprocess_code_B6(zthresh,folders,pwd,root_path,d2,ecog_grid,grid_layout,...
    elecmatrix,bpFilt,d1);
disp(filename)
load(filename)

%run the decoding pipeline
% B6
bad_ch = [ 15    24    78   100   103   107   143   146   155   185   253];

if zthresh==0
    output_filename = 'B6_Decoding_hG_Res_Waves_Zthresh_0.mat';
elseif zthresh==0.5
    output_filename = 'B6_Decoding_hG_Res_Waves_Zthresh_pt5.mat';
elseif zthresh==1
    output_filename = 'B6_Decoding_hG_Res_Waves_Zthresh_1.mat';
end

res_overall=[];
acc_wave_overall=[];
acc_nonwave_overall=[];
for iter=1:5

    % 1 random duration matching
    condn_data_wave_og = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);

    % n CV random split of trials
    iterations=10;
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave_og, iterations);

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave_og, iterations);

    res=[];
    for i=1:size(acc_nonwave,1)
        tmp=squeeze((acc_nonwave(i,:,:)));
        tmp1=squeeze((acc_wave(i,:,:)));
        res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
    end
    [mean(res)   mean((res(:,2) - res(:,1))./res(:,1))]

    res_overall = cat(3,res_overall,res);
    acc_wave_overall = cat(3,acc_wave_overall,squeeze(mean(acc_wave,1)));
    acc_nonwave_overall = cat(3,acc_nonwave_overall,squeeze(mean(acc_nonwave,1)));
    save(output_filename,'res_overall','acc_wave_overall','acc_nonwave_overall')

end

load('B6_Decoding_hG_Res_Waves_Zthresh_1.mat')
res=squeeze(mean(res_overall,3));
mean(res(:,2) - res(:,1))
[mean(res)   mean((res(:,2) - res(:,1))./res(:,1))]


%% B3 arrow

clear
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
cd(root_path)
%load session_data_B3_Hand
load session_data_B3
load('ECOG_Grid_8596_000067_B3.mat')
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
d1 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',1e3);
d2 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',50);

bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',1e3); % center freq is 110


imaging_B3_waves;
len_days = min(11,length(session_data));
num_targets=7;
close all

%%%%% z>pt5 or z>1
%get the data
zthresh=0;
filename = run_preprocess_code_B3(zthresh,session_data,pwd,root_path,d2,ecog_grid,grid_layout,...
    elecmatrix,bpFilt,d1);
disp(filename)
load(filename)

%run the decoding pipeline
bad_ch = [];

if zthresh==0
    output_filename = 'B3_Decoding_hG_Res_Waves_Zthresh_0.mat';
elseif zthresh==0.5
    output_filename = 'B3_Decoding_hG_Res_Waves_Zthresh_pt5.mat';
elseif zthresh==1
    output_filename = 'B3_Decoding_hG_Res_Waves_Zthresh_1.mat';
end

res_overall=[];
acc_wave_overall=[];
acc_nonwave_overall=[];
iterations=10;
for iter=1:5

    % 1 random duration matching
    condn_data_wave_og = get_condn_data_wave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave_B3(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);

    % n CV random split of trials   
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave_og, iterations);

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave_og, iterations);

    res=[];
    for i=1:size(acc_nonwave,1)
        tmp=squeeze((acc_nonwave(i,:,:)));
        tmp1=squeeze((acc_wave(i,:,:)));
        res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
    end
    [mean(res)   mean((res(:,2) - res(:,1))./res(:,1))]

    res_overall = cat(3,res_overall,res);
    acc_wave_overall = cat(3,acc_wave_overall,squeeze(mean(acc_wave,1)));
    acc_nonwave_overall = cat(3,acc_nonwave_overall,squeeze(mean(acc_nonwave,1)));
    save(output_filename,'res_overall','acc_wave_overall','acc_nonwave_overall')

end

%load('B3_Decoding_hG_Res_Waves_Zthresh_pt5.mat')
res=squeeze(mean(res_overall,3));
mean(res(:,2) - res(:,1))
[mean(res)   mean((res(:,2) - res(:,1))./res(:,1))]


%%%%% STATS FOR THE FIGURE FOR DROP IN DECODING PERFORMANCE FOR Z=0



%% plotting overall and stats


