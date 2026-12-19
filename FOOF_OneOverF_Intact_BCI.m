%% FOR FIG 2
% goal here is to highlight ERPs and 1/f for hG and also for mu, in BCI and
% intact individuals. While mu has a power increase during imagined BCI
% movements, there is ERD in intact movements.

%% INIT
clc;clear

if ispc
    addpath('C:\Users\nikic\Documents\MATLAB')
    addpath('C:\Users\nikic\Documents\MATLAB\CircStat2012a')
    addpath('C:\Users\nikic\Documents\GitHub\ECoG_BCI_HighDim\helpers')
    addpath(genpath('C:\Users\nikic\Documents\GitHub\ECoG_BCI_TravelingWaves\wave-matlab-master\wave-matlab-master'))
    addpath('C:\Users\nikic\Documents\GitHub\ECoG_BCI_TravelingWaves')

else

    addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
    addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))

end

%% LOOK AT SMOOTHED NEURAL FEATURES ALPHA BAND ACTIVITY
% arrow / hand task

root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker';
subfolders = '20240712/Robot3DArrow';
filepath=fullfile(root_path,subfolders);
cd(filepath)

load('ECOG_Grid_8596_000067_B3.mat')

files = findfiles('.mat',filepath,1)';

files1=[];
for i=1:length(files)
    if isempty(regexp(files{i},'kf_params'))
        files1=[files1;files(i)];
    end
end
files=files1;


% generate ERPs
load(files{1})
Params = TrialData.Params;
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',1e3);
ERP=[];
ERP_beta=[];
ERP_hg=[];

ERP_beta_NF=[];
ERP_hG_NF=[];
for ii=127:length(files)
    disp(ii/length(files)*100)
    loaded=true;
    try
        load(files{ii})
    catch
        loaded=false;
    end

    if loaded && (TrialData.TargetID==1 )

        data_trial = (TrialData.BroadbandData');
        task_state = TrialData.TaskState;
        kinax1 = find(task_state==1);
        kinax2 = find(task_state==2);
        kinax3 = find(task_state==3);
        kinax4 = find(task_state==4);

        data0 = cell2mat(data_trial(kinax1));
        data1 = cell2mat(data_trial(kinax2));
        data2 = cell2mat(data_trial(kinax3));
        data3 = cell2mat(data_trial(kinax4));
        l0 = size(data0,1);
        l1 = size(data1,1);
        l2 = size(data2,1);
        l3 = size(data3,1);

        %neural features
        tmp_data = TrialData.SmoothedNeuralFeatures;
        tmp_data = tmp_data(1:16);
        tmp_data = cell2mat(tmp_data)';

        tmp_data_alpha = tmp_data(:,769:1024);%beta 1025:1280, alpha 769:1024
        m = mean(tmp_data_alpha(1:5,:),1);
        s = std(tmp_data_alpha(1:5,:),1);
        tmp_data_alpha = (tmp_data_alpha-m)./s;
        ERP_beta_NF= cat(3,ERP_beta_NF,tmp_data_alpha);


        tmp_data_hg = tmp_data(:,1537:end);
        m = mean(tmp_data_hg(1:5,:),1);
        s = std(tmp_data_hg(1:5,:),1);
        tmp_data_hg = (tmp_data_hg-m)./s;
        ERP_hG_NF= cat(3,ERP_hG_NF,tmp_data_hg);



        data_trial = cell2mat(data_trial);
        data_trial0=data_trial;

        % filter in mu
        data_trial = filter(bpFilt,data_trial);
        data_trial = abs(hilbert(data_trial));

        % filter in beta
        tmp_beta=[];
        for j=4:5
            tmp = filtfilt(Params.FilterBank(j).b,Params.FilterBank(j).a,...
                data_trial0);
            tmp = abs(hilbert(tmp));
            tmp_beta = cat(3,tmp_beta,tmp);
        end
        tmp_beta = squeeze(mean(tmp_beta,3));

        % filter in hG
        tmp_hg=[];
        for j=9:16
            tmp = filtfilt(Params.FilterBank(j).b,Params.FilterBank(j).a,...
                data_trial0);
            tmp = abs(hilbert(tmp));
            tmp_hg = cat(3,tmp_hg,tmp);
        end
        tmp_hg = squeeze(mean(tmp_hg,3));

        % segment and epoch
        l0=200; % removing the first 200ms
        data_ep = data_trial(l0+1:end,:); % take from state 1 onwards
        data_ep_beta = tmp_beta(l0+1:end,:); % take from state 1 onwards
        data_ep_hg = tmp_hg(l0+1:end,:); % take from state 1 onwards

        % zscore
        m = mean(data_ep(1:800,:),1);
        s = std(data_ep(1:800,:),1);
        data_ep = (data_ep-m)./s;

        m = mean(data_ep_beta(1:800,:),1);
        s = std(data_ep_beta(1:800,:),1);
        data_ep_beta = (data_ep_beta-m)./s;

        m = mean(data_ep_hg(1:800,:),1);
        s = std(data_ep_hg(1:800,:),1);
        data_ep_hg = (data_ep_hg-m)./s;

        % store
        ERP = cat(3,ERP,data_ep(1:3.2e3,:));
        ERP_beta = cat(3,ERP_beta,data_ep_beta(1:3.2e3,:));
        ERP_hg = cat(3,ERP_hg,data_ep_hg(1:3.2e3,:));

    end

end

% arrow imagined
% first 800 is state 1
% next 1000 is state 2
% next 5000 is state 3
% next 500 is state 4

tmp = squeeze(mean(ERP,3));
tmp_beta = squeeze(mean(ERP_beta,3));
tmp_hg = squeeze(mean(ERP_hg,3));



ch=[137	143	148	152
    159	160	30	28
    134	140	170	174
    49	45	41	38
    221	62	59	56];
%ch=137;
% ch=[185	188	191	64	61
% 165	168	172	176	180
% 43	39	36	33	161
% 94	90	86	83	80
% 210	213	216	220	224];

figure;hold on
%plot(tmp(:,ch),'LineWidth',1)
%plot(tmp_beta(:,ch),'LineWidth',1)
plot(mean(tmp(:,ch),2),'LineWidth',2)
plot(mean(tmp_beta(:,ch),2),'LineWidth',2)
plot(mean(tmp_hg(:,ch),2),'LineWidth',2)
%vline([1e3 2e3])
vline([800 1800 ])
plot_beautify
%xlim([0 4000])
hline(0,'--r')
legend({'Mu','Alpha','hG'})
xlabel('Time (ms)')
ylabel('Amplit.')
title('Avg all M1/S1 channels')

figure;
hold on
ch=140;
tmp_beta = squeeze(mean(ERP_beta_NF,3));
tmp_hg = squeeze(mean(ERP_hG_NF,3));
plot(mean(tmp_beta(:,ch),2),'LineWidth',2)
plot(mean(tmp_hg(:,ch),2),'LineWidth',2)
%vline([1e3 2e3])
vline([5 10])
plot_beautify
%xlim([0 4000])
hline(0,'--r')
legend({'Alpha','hG'})
xlabel('Time (ms)')
ylabel('Amplit.')
title('Avg all M1/S1 channels')




%% imaging;
imaging_B3_waves;
close all


%% LOOK AT 1/F AND POWER IN STATE 3 VS. 1
%BCI - B3

d1 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',13,'HalfPowerFrequency2',30, ...
    'SampleRate',1e3); % center freq is 8.5
subj='B1';


if strcmp(subj,'B3')
    % b3
    root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
    cd(root_path)
    %load session_data_B3_Hand
    load session_data_B3
    load('ECOG_Grid_8596_000067_B3.mat')

    len_days = min(11,length(session_data));
    num_targets=7;
end

if strcmp(subj,'B1')
    % b1
    root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/';
    cd(root_path)
    load('ECOG_Grid_8596_000067_B3.mat')
    folders={'20240515', '20240517', '20240614', ...
        '20240619', '20240621', '20240626',...
        '20240710','20240712','20240731'};
    num_targets=7;
end

if strcmp(subj,'B6')
    root_path='/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6';
    cd(root_path)
    load('ECOG_Grid_8596_000067_B3.mat')
    folders = {'20250530','20250610','20250624','20250703','20250708','20250717',...
        '20250917','20250924','20251203','20251204','20251210','20260116'};
end

pow_days=[];

for days=4%:len_days

    disp(['Processing day ' num2str(days)])


    if strcmp(subj,'B3')

        folders_imag =  strcmp(session_data(days).folder_type,'I');
        folders_online = strcmp(session_data(days).folder_type,'O');
        folders_batch = strcmp(session_data(days).folder_type,'B');
        folders_batch1 = strcmp(session_data(days).folder_type,'B1');
        imag_idx = find(folders_imag==1);
        online_idx = find(folders_online==1);
        batch_idx = find(folders_batch==1);
        batch_idx1 = find(folders_batch1==1);
        online_idx=[online_idx batch_idx batch_idx1];
        %online_idx=[online_idx batch_idx batch_idx1];
        %online_idx = [batch_idx batch_idx1];

    else
        folderpath = fullfile(root_path,folders{days},'Robot3DArrow');
        % if i<=2
        %     folderpath = fullfile(root_path,folders_robot{i},'Robot3D');
        % else
        %     folderpath = fullfile(root_path,folders_robot{i},'RealRobotBatch');
        % end
        D= dir(folderpath);
        D = D(3:end);
        imag_idx=[];
        online_idx=[];
        for j=1:length(D)
            subfoldername = dir(fullfile(folderpath,D(j).name));
            if length(subfoldername)>2
                if strcmp(subfoldername(3).name,'Imagined')
                    imag_idx=[imag_idx j];
                elseif strcmp(subfoldername(3).name,'BCI_Fixed')
                    online_idx=[online_idx j];
                end
            end
        end
    end




    % %%%%%% get imagined data files
    % folders = session_data(days).folders(imag_idx);
    % day_date = session_data(days).Day;
    % files=[];
    % for ii=1:length(folders)
    %     folderpath = fullfile(root_path, day_date,'HandImagined',folders{ii},'Imagined');
    %     %folderpath = fullfile(root_path, day_date,'Robot3DArrow',folders{ii},'Imagined');
    %     %cd(folderpath)
    %     files = [files;findfiles('mat',folderpath)'];
    % end

    % online data files
    if strcmp(subj,'B3')
        folders = session_data(days).folders(online_idx);
        day_date = session_data(days).Day;
        files=[];
        for ii=1:length(folders)
            %folderpath = fullfile(root_path, day_date,'HandOnline',folders{ii},'BCI_Fixed');
            folderpath = fullfile(root_path, day_date,'Robot3DArrow',folders{ii},'BCI_Fixed');
            %cd(folderpath)
            files = [files;findfiles('mat',folderpath)'];
        end

    else
        files=[];
        for ii=1:length(online_idx)
            imag_folderpath = fullfile(folderpath, D(online_idx(ii)).name,'BCI_Fixed');
            files = [files;findfiles('mat',imag_folderpath)'];
        end
    end

    % perform 1/f over all channels in state 1 and state 3 as comparison
    % also get power in each state
    pow_s1=[];pow_s2=[];pow_s3=[];pow_s4=[];
    for ii=1:length(files)
        disp(ii/length(files)*100)
        loaded=true;
        try
            load(files{ii})
        catch
            loaded=false;
        end

        if loaded% && (TrialData.TargetID==1 )

            data_trial = (TrialData.BroadbandData');
            task_state = TrialData.TaskState;
            kinax1 = find(task_state==1);
            kinax2 = find(task_state==2);
            kinax3 = find(task_state==3);
            kinax4 = find(task_state==4);

            data0 = cell2mat(data_trial(kinax1));
            data1 = cell2mat(data_trial(kinax2));
            data2 = cell2mat(data_trial(kinax3));
            data3 = cell2mat(data_trial(kinax4));
            l0 = size(data0,1);
            l1 = size(data1,1);
            l2 = size(data2,1);
            l3 = size(data3,1);
            l = [l0 l1 l2 l3];
            l = cumsum(l);

            data_trial = cell2mat(data_trial);
            data_trial0=data_trial;

            % filter in mu
            data_trial = filter(d1,data_trial);
            data_trial = abs(hilbert(data_trial));

            % baseline it all to state 1
            m = mean(data_trial(1:l0,:),1);
            s = std(data_trial(1:l0,:),1);
            data_trial = (data_trial-m)./s;

            % get average power within each state
            a = mean(data_trial(1:l(1),:),1);
            pow_s1 = cat(2,pow_s1,a');
            
            a = mean(data_trial(l(1)+1:l(2),:),1);
            pow_s2 = cat(2,pow_s2,a');

            a = mean(data_trial(l(2)+1:l(3),:),1);
            pow_s3 = cat(2,pow_s3,a');

            a = mean(data_trial(l(3)+1:l(4),:),1);
            pow_s4 = cat(2,pow_s4,a');
        end
    end


    a=mean(pow_s1,2);
    b=mean(pow_s2,2);
    c=mean(pow_s3,2);
    d=mean(pow_s4,2);
    figure;
    boxplot([a b c d])
    title(['Day ' num2str(days)])
    plot_beautify
    hline(0,'--r')

end



%% LOOK AT 1/F AND POWER IN STATE 3 VS. 1
%ACTUAL MOTOR CONTROL
% EC189

clc;clear


% loading data
get_data_analyses_EC189
imaging_EC189
close all


cd('/media/user/Data/ecog_data/ECoG LeapMotion/Raw Data/EC189_ProcessingForNikhilesh/EC189/')


ecog_grid=[];
k=1;
for i=1:16:256
    ecog_grid(k,:) = i:i+15;
    k=k+1;
end
ecog_grid = flipud(ecog_grid);

%%% OTHER ANALYSES
% get power of LoMU in move, hold and rest states?
load('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6/20251203/Robot3DArrow/133334/Imagined/Data0001.mat')
Params=TrialData.Params;
filterbank=[];k=1;
for i=9:16
    [b,a]=butter(3,Params.FilterBank(i).fpass/(Fs/2));
    filterbank(k).b=b;
    filterbank(k).a=a;
    filterbank(k).fpass=Params.FilterBank(i).fpass;
    k=k+1;
end


% mu might be 5.5 to 8.5Hz since peak is around 7Hz 
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',5.5,'HalfPowerFrequency2',8.5, ...
    'SampleRate',Fs);

% bpFilt1 = designfilt('bandpassiir','FilterOrder',4, ...
%     'HalfPowerFrequency1',8,'HalfPowerFrequency2',13, ...
%     'SampleRate',Fs);

bpFilt1 = designfilt('lowpassiir', 'FilterOrder', 4, ...
               'HalfPowerFrequency', 3, 'SampleRate', Fs);


%ch= [204:209 219:224];
ch=1:256;

% get mu and hg
mu = [];hg=[];
alp=[];
mu = filtfilt(bpFilt,lfp(:,ch));
mu = abs(hilbert(mu));
%mu = mean(mu,2);
%mu=zscore(mu);

alp = filtfilt(bpFilt1,lfp(:,ch));
%alp = abs(hilbert(alp));
%alp = mean(alp,2);
%alp=zscore(alp);

tmp_hg=[];
for j=1:8
    tmp = filtfilt(filterbank(j).b,filterbank(j).a,...
        lfp(:,ch));
    tmp = abs(hilbert(tmp));
    tmp_hg = cat(3,tmp_hg,tmp);
end
tmp_hg = squeeze(mean(tmp_hg,3));
hg=tmp_hg;
%hg = squeeze(mean(tmp_hg,2));
%hg=zscore(hg);


% get a sense of the timing of events
trial_times=[];
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    trial_times(i,:) = timings;
end

trial_times(2:end,1) - trial_times(1:end-1,3);

% plot
% also extract power spectrum within each signal portion (1/f)
figure;
hold on
plot(lfp_time,smooth(zscore(hg(:,250)),100))
plot(lfp_time,smooth(zscore(mu(:,250)),100))
legend({'hG','mu'})

%%%% plot kinematics by extracting full kinematics
kin_ep=[];tmp=[];
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    go_time = trial_timings(i).movement.cue(1).time; %rest
    st = go_time-0; % start from rest period
    stp = go_time+11; %covers 5s of rest, 4s of hold and 2s of movement
    index = (kin_time_resample >= st) .* (kin_time_resample<=stp);
    if sum(index) == 5594
        [aa bb] = find(index==1);
        index(aa+1)=1;
    end
    kin_ep(:,i) = kindata_full_length_resampled(logical(index),13);
    tmp(i) = sum(index);
end
tt = (1/Fs)*[0:(size(kin_ep,1)-1)];
figure;plot(tt,mean(kin_ep,2))
vline([5 9])


mu_ep=[];
hg_ep=[];
alp_ep=[];
kin_ep=[];
osc_clus=[];
stats=[];
pow_freq=[];
ffreq=[];
hold_dur = [];
lfp_epochs={};
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    for j=1:length(timings)
        vline(timings(1),'r') % rest
        vline(timings(2),'y') % hold
        vline(timings(3),'g') % go
    end
    go_time = trial_timings(i).movement.cue(2).time; %anin
    st = go_time-1; % go back 1s into the rest period
    stp = go_time+7; % average hold time is 4s, go period is 3s.

    hold_dur(i) = trial_timings(i).movement.cue(3).time - ...
        trial_timings(i).movement.cue(2).time;

    index = (kin_time_resample >= st) .* (kin_time_resample<=stp);
    kin_ep(:,i) = kindata_full_length_resampled(logical(index),13);

    index = (lfp_time >= st) .* (lfp_time<=stp);
    mu_ep(:,:,i) = mu(logical(index),:);
    hg_ep(:,:,i) = hg(logical(index),:);
    alp_ep(:,:,i) = alp(logical(index),:);

    % only during the go period or hold period for 1/f
    st = trial_timings(i).movement.cue(2).time; %anin
    %stp = trial_timings(i).movement.cue(3).time; %anin
    stp=st+3; % duration
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = lfp(logical(index),:);

    lfp_epochs{i}=data;

    spectral_peaks=[];
    stats_tmp=[];
    parfor ii=1:size(data,2)
        x = data(:,ii);

        [Pxx,F] = pwelch(x,512,256,512,Fs);
        %[Pxx,F] = pwelch(x,1024,512,1024,1e3);
        %[Pxx,F] = pwelch(x,hamming(1000),500,2048,1000);
        pow_freq = [pow_freq;Pxx' ];
        ffreq = [ffreq ;F'];
        idx = logical((F>0) .* (F<=40));
        F1=F(idx);
        F1=log2(F1);
        power_spect = Pxx(idx);
        power_spect = log2(power_spect);
        tb=fitlm(F1,power_spect,'RobustOpts','on');
        stats_tmp = [stats_tmp tb.Coefficients.pValue(2)];
        bhat = tb.Coefficients.Estimate;
        x = [ones(length(F1),1) F1];
        yhat = x*bhat;

        %plot
        % figure;
        % plot(F1,power_spect,'LineWidth',1);
        % hold on
        % plot(F1,yhat,'LineWidth',1);

        % get peaks in power spectrum at specific frequencies
        power_spect = zscore(power_spect - yhat);
        [aa ,bb]=findpeaks(power_spect);
        peak_loc = bb(find(power_spect(bb)>1));
        freqs = 2.^F1(peak_loc);
        pow = power_spect(peak_loc);

        %store
        spectral_peaks(ii).freqs = freqs;
        spectral_peaks(ii).pow = pow;

    end


    % getting oscillation clusters
    if ~isempty(spectral_peaks)
        osc_clus_tmp=[];
        for f=2:40
            ff = [f-1 f+1];
            tmp=0;ch_tmp=[];
            for j=1:length(spectral_peaks)
                freqs = spectral_peaks(j).freqs;
                for k=1:length(freqs)
                    if ff(1) <= freqs(k)  && freqs(k) <= ff(2)
                        tmp=tmp+1;
                        ch_tmp = [ch_tmp j];
                    end
                end
            end
            osc_clus_tmp = [osc_clus_tmp tmp];
        end
        osc_clus = [osc_clus;osc_clus_tmp];
    end

end

% lfp_epochs is a cell with each cell TXCh data matrix
%save lfp_epochs_moveState lfp_epochs Fs bad_chI -v7.3 



% plot oscillation clusters
f=2:40;
figure;
hold on
plot(f,osc_clus/227,'Color',[.5 .5 .5 .5],'LineWidth',.5)
plot(f,mean(osc_clus,1)/227,'b','LineWidth',2)
xlabel('Freq.')
ylabel('Prop of channels')
plot_beautify
title('1/f sig.')

% plot power spectrum
figure;
hold on
plot(ffreq(1,:),log10(pow_freq'),'Color',[.5 .5 .5 .5])
plot(ffreq(1,:),log10(mean(pow_freq,1)),'k','LineWidth',2)
xlim([0 200])
ylim([-17 -9])

m = mean(mu_ep(1:254*2,:,:),1);
s = std(mu_ep(1:254*2,:,:),1);
mu_ep = (mu_ep-m)./s;

m = mean(hg_ep(1:254*2,:,:),1);
s = std(hg_ep(1:254*2,:,:),1);
hg_ep = (hg_ep-m)./s;

m = mean(alp_ep(1:254*2,:,:),1);
s = std(alp_ep(1:254*2,:,:),1);
alp_ep = (alp_ep-m)./s;


% getting average hG power over grid 
dur = diff(trial_times')';
hold_dur1 = round(Fs*hold_dur');% in samples, duration of hold
hg_pow=[];
pow_s1=[];
pow_s2=[];
pow_s3=[];
aa=[];len=[];
for i=1:length(hold_dur1)
    %tmp = squeeze(mu_ep(:,:,i)); 
    tmp = squeeze(hg_ep(:,:,i)); 
    % first 1s or 508 samples is rest (baseline)
    %idx = 509: (509+hold_dur1(i));
    idx = (509+hold_dur1(i)):size(tmp,1);
    %hg_pow(:,i) = mean(tmp(idx,:),1);
    hg_pow(:,i) = mean(tmp(idx,:));
    aa=[aa;tmp(idx,:)];
    len=[len;length(idx)];

    
    % states 1,2,3, mu
    tmp = squeeze(mu_ep(:,:,i)); 
    idx=1:508;
    pow_s1(:,i) = mean(tmp(idx,:),1);
    
    idx = 508 + (1:hold_dur1(i));
    pow_s2(:,i) = mean(tmp(idx,:),1);
    
    idx = (508 + hold_dur1(i)):size(tmp,1);
    pow_s3(:,i) = mean(tmp(idx,:),1);
end

% cd('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves')
% save EC189_Mu_Power pow_s3 pow_s2 pow_s1 bad_chI -v7.3

pow_s1a = mean(pow_s1(:,:),2);
pow_s2a = mean(pow_s2(:,:),2);
pow_s3a = mean(pow_s3(:,:),2);
figure;
hold on
boxplot([pow_s1a pow_s2a pow_s3a])
hline(0,'--r')
xticks([1:3])
xticklabels({'Rest','Hold','Move'})
ylim([-1.25 3.5])
plot_beautify
ylabel('Z-score relative to rest')
xlim([1.5 3.5])


% plotting mu power
val=pow_s2a-pow_s3a;
%val=pow_s3a;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*2;    
    if ms>=0.0 && bad_chI(j)
        e_h = el_add(elecmatrix(j,:), 'color', 'b','msize',abs(ms));
    elseif ms<0 && bad_chI(j)
        e_h = el_add(elecmatrix(j,:), 'color', 'r','msize',abs(ms));
    end
end
set(gcf,'Color','w')
title('EC 189 Mu power (hold-move)')
sum(val(bad_chI)>0)/sum(bad_chI)

% plotting hG power
tmp = mean(hg_pow,2);
figure;
imagesc(tmp(ecog_grid))
% plot on grid
val=tmp;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*16;
    c='b';
    if ms>0.5
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
        %e_h = el_add(elecmatrix(j,:), 'color', c,'msize',10);
    end
end
sgtitle('hG power during movement')

% plotting PCs first
[coeff,score,latent]=pca(aa);
tmp=coeff(:,1);
figure;
imagesc(tmp(ecog_grid))
% plot on grid
val=tmp;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = (val(j)*60);    
    if ms>=0
        c='r';
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    else
        c='b';
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end



% ERPs
figure;
hold on
ch=235; 
hg_ep1 = squeeze(mean(hg_ep(:,ch,:),3));
alp_ep1 = squeeze(mean(alp_ep(:,ch,:),3));
mu_ep1 = squeeze(mean(mu_ep(:,ch,:),3));
tt=-1:(1/Fs):7;
if length(tt)>size(alp_ep1,1)
    tt=tt(1:end-1);
end
plot(tt,mean(hg_ep1,2),'b','LineWidth',1)
plot(tt,mean(mu_ep1,2),'r','LineWidth',1)
plot(tt,mean(alp_ep1,2),'k','LineWidth',1)
vline([0 3.7])
hline(0)
xlim([-1 6])
legend({'hG','narrow mu','brdband mu (8-13Hz)'})
xlabel('Time (s)')
ylabel('Z score')
plot_beautify
axis tight
title('Amplitude ERPs M1 Channel')


% ERPs for mu
ch=249;
mu_ep1 = squeeze((mu_ep(:,ch,:)));
tt=-1:(1/Fs):7;
if length(tt)>size(mu_ep1,1)
    tt=tt(1:end-1);
end
figure
m = mean(mu_ep1,2);
mb = sort(bootstrp(1000,@mean,mu_ep1'));
[fillhandle,msg]=jbfill(tt,(mb(25,:)),(mb(975,:))...
        ,[0.2 0.2 0.8],[0.2 0.2 0.8],1,.25);
hold on
plot(tt,m,'Color','b','LineWidth',1)
vline([0 3.7])
hline(0)
xlim([-1 6])
xlabel('Time (s)')
ylabel('Z score')
plot_beautify
axis tight

close all


%%%% MU TRAVELING WAVE ANALYSES
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',5.5,'HalfPowerFrequency2',8.5, ...
    'SampleRate',Fs);

% bpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
%                'HalfPowerFrequency', 3, 'SampleRate', Fs);

hGFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',Fs);



ch=1:256;

hg = filtfilt(hGFilt,zscore(lfp(:,ch)));
hg = abs(hilbert(hg));
hg_mu = filtfilt(bpFilt,hg);
hg_mu  = hilbert(hg_mu);

mu_signal = filtfilt(bpFilt,zscore(lfp(:,ch)));
mu_wave = hilbert(mu_signal);
mu_pow = abs(mu_wave);
%mu_wave(:,bad_ch) = 1e-8*randn(size(mu_wave(:,bad_ch)));


% mask
mask = bad_chI(ecog_grid);

%analyze
dcyc_move = [];
dcyc_hold = [];
wave_f = [];
wave_dur = [];
mu_pow_waves=[];
mu_pow_non_waves=[];
stats={};
stats_move={};
kin_var_waves=[];kin_var_nonwaves=[];
hold_mu={};
hold_wave_len=[];
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    % for j=1:length(timings)
    %     vline(timings(1),'r') % rest
    %     vline(timings(2),'y') % hold
    %     vline(timings(3),'g') % go
    % end


    %%%% HOLD PERIOD %%%%%%
    %%%% main
    st = trial_timings(i).movement.cue(2).time; %anin    
    st = st+0.3;
    %stp=st+2.5;
    stp = trial_timings(i).movement.cue(3).time; %anin    
    %%%% main end

    %%% for movement
    % st = trial_timings(i).movement.cue(3).time; %anin  
    % st=st+0.5;
    % stp = st+3;

    % if stp-st > 3
    %     stp=st+3;
    % end
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = mu_wave(logical(index),:); % hilbert of mu
    data_pow = mu_pow(logical(index),:); %mu amplitude
    hg_mu_data = hg_mu(logical(index),:); %hilbert of hg mu

    % downsample to 50Hz
    tx = (1/Fs)*[0:size(data,1)-1];
    df = resample(data,tx,50); %hilbert of mu
    df_pow = resample(data_pow,tx,50); %mu amplitude
    hg_mu_data = resample(hg_mu_data,tx,50); %hilbert of hg mu
    hold_mu{i} = df;

    % get kinematic data and downsample
    index = (kin_time_resample >= st) .* (kin_time_resample<=stp);    
    kindata = kindata_full_length_resampled(logical(index),13:15);
    tx = (1/Fs)*[0:size(kindata,1)-1];
    kindata = resample(kindata,tx,50); %hilbert of mu
    kindata = kindata(:,1);
    %[c,s,l]=pca(kindata);

    
    % detect waves based on spatiotemporally stable phase gradients    
    planar_val_time=[];
    parfor t=1:size(df,1)        
        % estimate planar waves across mini grid
        tmp = df(t,:);
        tmp(bad_ch)= NaN + 1i*NaN;
        xph = tmp(ecog_grid);
        %[planar_val,aa,bb] = planar_stats_muller_intact(xph,mask);        
        [planar_val,aa,bb] = planar_stats_muller(xph);   
        planar_val(mask==0) = NaN +1i*NaN;
        planar_val_time(t,:,:) = planar_val;
    end

    stab=[];
    for k=2:size(planar_val_time,1)
        xt = planar_val_time(k,:,:);xt=xt(:);
        xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
        stab(k-1) = - nanmean(abs(xt - xtm1));
    end
    stab1 = zscore(stab(1:end));
    [out,st,stp] = wave_stability_detect(stab1,0,3);
    t = length(stab1) * 20/1e3;
    ff1 = length(out)/t; % frequency/s
    d = mean(out) * 20/1e3; %duration in s
    dcyc=ff1*d;
    dcyc_hold =  [dcyc_hold dcyc];
    hold_wave_len = [hold_wave_len sum(out)];

    %%%% get mu power and plv within wave periods
    tmp={};tmp_mu={};I=ones(length(stab1)+1,1);
    tmp_hg_mu={};
    tmp_kin={};
    for k=1:length(st)
        tmp{k} = df_pow(st(k):stp(k),bad_chI); %mu amplitude
        tmp_mu{k} = df(st(k):stp(k),bad_chI); %hilbert of mu
        tmp_hg_mu{k} = hg_mu_data(st(k):stp(k),bad_chI); %hilbert of hg mu
        I(st(k):stp(k))=0;
        %tmp_kin{k} = std(kindata(st(k):stp(k)))/mean(kindata(st(k):stp(k)));
        tmp_kin{k} = (kindata(st(k):stp(k)));
    end
    % power
    tmp = cell2mat(tmp');
    mu_pow_waves = [mu_pow_waves ;nanmean(tmp,1)];

    %plv
    tmp_mu = angle(cell2mat(tmp_mu'));
    tmp_hg_mu = angle(cell2mat(tmp_hg_mu'));
    res_wave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    kin_waves = std(cell2mat(tmp_kin'));
    stats(i).plv_wave = res_wave;
    stats(i).kin_wave = kin_waves;
    kin_var_waves(i) = kin_waves;


    %%%% get mu power within non wave periods
    I = logical(I);
    % power
    tmp_nonwave = df_pow(I,bad_chI);
    mu_pow_non_waves = [mu_pow_non_waves ;nanmean(tmp_nonwave,1)];
    % plv
    tmp_mu = angle(df(I,bad_chI));
    tmp_hg_mu = angle(hg_mu_data(I,bad_chI));
    res_nonwave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    stats(i).plv_nonwave = res_nonwave;

    % get kinematic var during non wave periods
    I = [0;diff(I)];
    [aa bb] = find(I==1);
    [aa1 bb1] = find(I==-1);
    tmp_kin={};
    for k=1:length(aa1)
        %tmp_kin{k} = std(kindata(aa(k):aa1(k)))/mean(kindata(aa(k):aa1(k)));
        tmp_kin{k} = (kindata(aa(k):aa1(k)));
    end
    kin_nonwaves = std(cell2mat(tmp_kin'));
    kin_var_nonwaves(i) = kin_nonwaves;
    stats(i).kin_nonwave = kin_nonwaves;




    %%%%% MOVE PERIOD %%%%%%
    st = trial_timings(i).movement.cue(3).time; %anin
    st=st+0.5;
    stp = st+3;    
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = mu_wave(logical(index),:); % hilbert of mu
    data_pow = mu_pow(logical(index),:); %mu amplitude
    hg_mu_data = hg_mu(logical(index),:); %hilbert of hg mu

    % downsample to 50Hz
    tx = (1/Fs)*[0:size(data,1)-1];
    df = resample(data,tx,50); %hilbert of mu
    df_pow = resample(data_pow,tx,50); %mu amplitude
    hg_mu_data = resample(hg_mu_data,tx,50); %hilbert of hg mu

    % detect waves based on spatiotemporally stable phase gradients    
    planar_val_time=[];
    parfor t=1:size(df,1)        
        % estimate planar waves across mini grid
        tmp = df(t,:);
        tmp(bad_ch)= NaN + 1i*NaN;
        xph = tmp(ecog_grid);
        %[planar_val,aa,bb] = planar_stats_muller_intact(xph,mask);        
        [planar_val,aa,bb] = planar_stats_muller(xph);        
        planar_val(mask==0) = NaN +1i*NaN;
        planar_val_time(t,:,:) = planar_val;
    end

    stab=[];
    for k=2:size(planar_val_time,1)
        xt = planar_val_time(k,:,:);xt=xt(:);
        xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
        stab(k-1) = - nanmean(abs(xt - xtm1));
    end
    stab1 = zscore(stab(1:end));
    [out,st,stp] = wave_stability_detect(stab1,0,3);
    t = length(stab1) * 20/1e3;
    ff1 = length(out)/t; % frequency/s
    d = mean(out) * 20/1e3; %duration in s
    dcyc=ff1*d;
    dcyc_move =  [dcyc_move dcyc];

    %%% new
    %%%% get mu power and plv within wave periods
    tmp={};tmp_mu={};I=ones(length(stab1)+1,1);
    tmp_hg_mu={};
    for k=1:length(st)
        tmp{k} = df_pow(st(k):stp(k),bad_chI); %mu amplitude
        tmp_mu{k} = df(st(k):stp(k),bad_chI); %hilbert of mu
        tmp_hg_mu{k} = hg_mu_data(st(k):stp(k),bad_chI); %hilbert of hg mu
        I(st(k):stp(k))=0;
    end
    % power
    tmp = cell2mat(tmp');
    %mu_pow_waves = [mu_pow_waves ;nanmean(tmp,1)];

    %plv
    tmp_mu = angle(cell2mat(tmp_mu'));
    tmp_hg_mu = angle(cell2mat(tmp_hg_mu'));
    res_wave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    stats_move(i).plv_wave = res_wave;


    %%%% get mu power within non wave periods
    I = logical(I);
    % power
    tmp_nonwave = df_pow(I,bad_chI);
    %mu_pow_non_waves = [mu_pow_non_waves ;nanmean(tmp_nonwave,1)];
    % plv
    tmp_mu = angle(df(I,bad_chI));
    tmp_hg_mu = angle(hg_mu_data(I,bad_chI));
    res_nonwave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    stats_move(i).plv_nonwave = res_nonwave;

end

figure;
boxplot([ dcyc_hold(:) dcyc_move(:)])
[p,h] = signrank(dcyc_hold,dcyc_move)

figure;
boxplot([mean(mu_pow_waves,2) mean(mu_pow_non_waves,2)])
p=signrank(mean(mu_pow_waves,2)', mean(mu_pow_non_waves,2)');
xticks(1:2)
xticklabels({'Wave','Non wave'})
ylabel('Mu power')
title(['pval of ' num2str(p)])
plot_beautify

res = get_plv_stats_intact(stats);
figure;boxplot(res(:,1)-res(:,2));hline(0)

% 
% res_EC189_Mu_hG_plv_waves = res;
% res_EC189_mu_pow_waves = mu_pow_waves;
% res_EC189_mu_pow_non_waves = mu_pow_non_waves;
% save EC189_PAC_MuPower_Waves_HoldPeriod res_EC189_Mu_hG_plv_waves ...
%     res_EC189_mu_pow_waves res_EC189_mu_pow_non_waves -v7.3



% null statistics for the duration of wave events in the real data
stat = sum(hold_wave_len);
boot=[];
for iter=6:20
    disp(['Processing null iteration ' num2str(iter)])
    %hold_mu_shuff = full_spatiotemporal_shuffle(hold_mu);
    %hold_mu_shuff = temporal_shuffle_complex_mu(hold_mu); %GOAT
    hold_mu_shuff = temporal_shuffle_all_trials_no_replace(hold_mu);
    %hold_mu_shuff = spatiotemporal_shuffle_complex_mu(hold_mu);
    hold_wave_len_tmp=[];
    parfor j=1:length(hold_mu_shuff)
        df = hold_mu_shuff{j};
        % detect waves based on spatiotemporally stable phase gradients
        planar_val_time=[];
        for t=1:size(df,1)
            % estimate planar waves across grid
            tmp = df(t,:);
            tmp(bad_ch)= NaN + 1i*NaN;
            xph = tmp(ecog_grid);
            %[planar_val,aa,bb] = planar_stats_muller_intact(xph,mask);
            [planar_val,aa,bb] = planar_stats_muller(xph);
            planar_val(mask==0) = NaN +1i*NaN;
            planar_val_time(t,:,:) = planar_val;
        end
        stab=[];
        for k=2:size(planar_val_time,1)
            xt = planar_val_time(k,:,:);xt=xt(:);
            xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
            stab(k-1) = - nanmean(abs(xt - xtm1));
        end
        stab1 = zscore(stab(1:end));
        [out,st,stp] = wave_stability_detect(stab1,0,3);
        hold_wave_len_tmp(j) = sum(out);
    end
    boot(iter) = sum(hold_wave_len_tmp);
end
max(1/length(boot),(sum(stat<=boot))/length(boot))
%%%%%

% phase amplitude coupling between the hG and mu at specific task phases
%bpfilt is the one for mu
close all

% phase amplitude coupling between the hG and mu at specific task phases
%bpfilt is the one for mu
hGFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',Fs);

% mu 
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',5.5,'HalfPowerFrequency2',8.5, ...
    'SampleRate',Fs);

%lowpassfilt
lpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
                'HalfPowerFrequency', 30, 'SampleRate', Fs);

% Example: Low-pass FIR filter for LFO
% bpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
%                'HalfPowerFrequency', 3, 'SampleRate', Fs);


% get filter bank approach
load('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/20240209/Robot3DArrow/141115/BCI_Fixed/Data0001.mat')
filterbank=[];
Params = TrialData.Params;
Params.Fs = Fs;
k=1;
for i=9:16
    [b,a] = butter(3,Params.FilterBank(i).fpass/(Params.Fs/2),'bandpass');
    %[b,a] = butter(3,Params.FilterBank(i).fpass/(Fs/2));
    filterbank(k).b = b;
    filterbank(k).a = a;
    k=k+1;
end

mu0 = filtfilt(bpFilt,zscore(lfp));
mu = angle(hilbert(mu0));

hg = filtfilt(hGFilt,zscore(lfp));
hg0 = abs(hilbert(hg));
hg = filtfilt(lpFilt,hg0);

% log spaced filterbank approach to get hg
tmp=zeros([8,size(lfp)]);
parfor i=1:length(filterbank)
    tmp(i,:,:) = abs(hilbert(...
        filter(filterbank(i).b,filterbank(i).b,zscore(lfp))));
end
hg_fb= squeeze(mean(tmp,1));
hg_mu0 = filtfilt(bpFilt,hg0);
hg_mu = angle(hilbert(hg_mu0));
hg_trialdata={};
hg_fb_trialdata={};
hg_mu_trialdata={};
mu_trialdata={};
raw_trialdata={};
mu_phase_trialdata={};
hgmu_phase_trialdata={};
plv_hold=[];
plv_move=[];
for i=1:length(trial_timings)

    % rest period
    %st = trial_timings(i).movement.cue(1).time; %anin
    %stp = trial_timings(i).movement.cue(2).time; %anin   

    % hold period
    st = trial_timings(i).movement.cue(2).time; %anin
    stp = trial_timings(i).movement.cue(3).time; %anin   
    %st = st+0.5;
    %stp=st+3;
    index = (lfp_time >= st) .* (lfp_time<=stp);
    
    hg1 = hg_mu(logical(index),:);    
    hg_mu_trialdata{i} = hg_mu0(logical(index),:);
    hg_trialdata{i} = hg(logical(index),:);
    hg_fb_trialdata{i} = hg_fb(logical(index),:);
    raw_trialdata{i} = lfp(logical(index),:);
    hgmu_phase_trialdata{i} = hg1;
    % hg1 = hg(logical(index),:);
    % hg1=zscore(hg1);
    % hg_mu = filtfilt(bpFilt,hg1);    
    % hg_mu = angle(hilbert(hg_mu));
    
    mu1 = mu(logical(index),:);
    mu_trialdata{i} = mu0(logical(index),:);
    mu_phase_trialdata{i} = mu1;
    % mu1=zscore(mu1);
    % mu1=angle(hilbert(mu1));
    
    tmp = circ_mean(mu1-hg1);
    plv_hold(i,:) = tmp;

    % move period
    st = trial_timings(i).movement.cue(3).time; %anin
    stp = st+3;    
    index = (lfp_time >= st) .* (lfp_time<=stp);
    
    hg1 = hg_mu(logical(index),:);
    % hg1 = hg(logical(index),:);
    % hg1=zscore(hg1);
    % hg_mu = filtfilt(bpFilt,hg1);
    % hg_mu = angle(hilbert(hg_mu));
    % 
    mu1 = mu(logical(index),:);
    % mu1=zscore(mu1);
    % mu1=angle(hilbert(mu1));
    % 
    tmp = circ_mean(mu1-hg1);
    plv_move(i,:) = tmp;
end

a = exp(1i*plv_hold);
a = mean(a,1);
a = abs(a);

b = exp(1i*plv_move);
b = mean(b,1);
b = abs(b);

% null hypothesis testing for each channel to see if phases are distributed
% uniformly around zero (means no PAC)
pval_hold=[];pval_move=[];
for i=1:size(plv_hold,2)
    if bad_chI(i)==0
        pval_hold(i)=NaN;
        pval_move(i)=NaN;
    else
        ang = plv_hold(:,i);
        [p,z]=circ_rtest(ang); 
        pval_hold(i) = p;

        ang = plv_move(:,i);
        [p,z]=circ_rtest(ang); 
        pval_move(i) = p;
    end
end
[pfdrh,pval] =fdr(pval_hold(~isnan(pval_hold)),0.05);
sum(pval_hold<=pfdrh)
sig_ch_hold = (pval_hold<=pfdrh);
[pfdrm,pval] =fdr(pval_move(~isnan(pval_move)),0.05);
sum(pval_move<=pfdrm)
sig_ch_move = (pval_move<=pfdrm);

% cd('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves')
% save EC189_sig_ch_mu_hG_PAC plv_move plv_hold ...
%     pval_hold pval_move sig_ch_hold sig_ch_move bad_chI -v7.3

% plot on brain 
% hold
figure;
val=a;
good_ch = find(bad_chI==1);
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;
    c='b'; 
    if ms>0.0 && bad_chI(j)==1 && sig_ch_hold(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify
% move
figure;
val=b;
good_ch = find(bad_chI==1);
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;
    c='b'; 
    if ms>0.0 && bad_chI(j)==1 && sig_ch_move(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify


figure;
boxplot([a(bad_chI)' b(bad_chI)'],'Notch','on')
xticks(1:2)
xticklabels({'Hold','Move'})
[p,h]=signrank(a(bad_chI),b(bad_chI))
ylabel('LFO hG PAC')
plot_beautify
title('EC189 hG LFO PAC')
yticks([0:.1:.9])
% 
% save sig_ch_LFO_hG_PAC plv_move plv_hold ...
%     pval_hold pval_move sig_ch_hold sig_ch_move bad_chI -v7.3

% plot on brain
val=b-a;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*16;
    c='b';
    if ms>0.0 && bad_chI(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify
title('EC 189 LFO hG PAC (hold)')
sum((b(bad_chI)'- a(bad_chI)')>0)/sum(bad_chI)

%%%% plotting the preferred phase angle relationships in PAC %%%%
a = exp(1i*plv_hold);
a = a(:,sig_ch_hold);
a = mean(a,1);
a1 = abs(a);
a = angle(a);
figure;rose(a,25)
plot_beautify
title('Prefrred PAC angle between Mu and hG')

%%%% single trial plotting (MAIN) %%%%
a = exp(1i*plv_hold);
a = mean(a,1);
a = abs(a);
[aa bb] = max(a)
hg_mu_trialdata = cell2mat(hg_mu_trialdata');
mu_trialdata = cell2mat(mu_trialdata');
hg_trialdata  = cell2mat(hg_trialdata');
hg_fb_trialdata = cell2mat(hg_fb_trialdata');
raw_trialdata = cell2mat(raw_trialdata');
mu_phase_trialdata =   cell2mat(mu_phase_trialdata');
hgmu_phase_trialdata =  cell2mat(hgmu_phase_trialdata');
tt=(1/Fs)*[0: size(mu_trialdata,1)-1];
% plotting mu and mu(hg)
figure;plot(tt,zscore(hg_mu_trialdata(:,87)))
hold on
plot(tt,zscore(mu_trialdata(:,87)))
xlim([tt(2.73e4) tt(2.81e4)]) %also 3.28 to 3.37 e4
xlim([tt(3.28e4) tt(3.37e4)]) %also 3.28 to 3.37 e4
legend('hG','Mu')
ylabel('Z-score')
xlabel('Time')
plot_beautify
% plotting mu and smoothed hg 
%figure;plot(tt,smooth(zscore(hg_trialdata(:,87)),10))
figure;plot(tt,(zscore(hg_trialdata(:,87))))
hold on
plot(tt,zscore(mu_trialdata(:,87)))
xlim([tt(2.73e4) tt(2.81e4)]) %also 3.28 to 3.37 e4
%xlim([tt(3.28e4) tt(3.37e4)]) %also 3.28 to 3.37 e4
legend('hG','Mu')
ylabel('Z-score')
xlabel('Time')
plot_beautify
% plotting mu and filterbank hg 
figure;plot(tt,smooth(zscore(hg_fb_trialdata(:,87)),10))
hold on
plot(tt,zscore(mu_trialdata(:,87)))
xlim([tt(2.73e4) tt(2.81e4)]) %also 3.28 to 3.37 e4
xlim([tt(3.28e4) tt(3.37e4)]) %also 3.28 to 3.37 e4
legend('hG','Mu')
ylabel('Z-score')
xlabel('Time')
plot_beautify

%%%% all at once (MAIN)
% first, plot the raw data
figure;
plot(tt,zscore(raw_trialdata(:,87)))
xlim([tt(2.73e4) tt(2.82e4)])
%xlim([tt(3.28e4) tt(3.37e4)])
xticks(53.75:0.25:55.25)
xticklabels(string(0.25:0.25:1.75))
xlabel('Time (s)')
ylabel('uV (z-score)')
ylim([-4 2.5])
plot_beautify

% plot hg raw, mu(hg) on top plot, and mu on bottom plot
figure;
subplot(2,1,1);hold on
plot(tt,(zscore(hg_trialdata(:,87))))
plot(tt,zscore(hg_mu_trialdata(:,87)))
xlim([tt(2.73e4) tt(2.82e4)])
xticks ''
%xticks(53.75:0.25:55.25)
%xticklabels(string(0.25:0.25:1.75))
%xlabel('Time (s)')
ylabel('Z-score')
legend({'hG','Mu of hG'})
plot_beautify
subplot(2,1,2)
plot(tt,zscore(mu_trialdata(:,87)),'k')
xlim([tt(2.73e4) tt(2.82e4)])
xticks(53.75:0.25:55.25)
xticklabels(string(0.25:0.25:1.75))
ylabel('Z-score')
legend('Mu')
xlabel('Time (s)')
plot_beautify


% plotting phase time series now on top of each other
figure;
hold on
plot(tt,((mu_phase_trialdata(:,87))))
plot(tt,(hgmu_phase_trialdata(:,87)))
xlim([tt(2.73e4) tt(2.82e4)])
xticks(53.75:0.25:55.25)
xticklabels(string(0.25:0.25:1.75))
xlabel('Time (s)')
ylabel('Phase (rad)')
plot_beautify
legend({'Mu Phase','Mu of hG Phase'})

% plot single channel PLV across trials, showing histogram of preferred
% phase angles
tmp = plv_hold(:,87);
tmp = mu_phase_trialdata(:,87) - hgmu_phase_trialdata(:,87);
pax = plot_phases(tmp);

% preferred angles at each electrode
a = exp(1i*plv_hold(:,sig_ch_hold));
a = mean(a,1);
a = angle(a);
pax = plot_phases(a);

% % now plot mu filtered, and high gamma
% figure;
% subplot(2,1,1)
% plot(tt,(zscore(hg_trialdata(:,87))))
% hold on
% plot(tt,zscore(mu_trialdata(:,87)))
% xlim([tt(2.73e4) tt(2.81e4)]) %also 3.28 to 3.37 e4
% %xlim([tt(3.28e4) tt(3.37e4)]) %also 3.28 to 3.37 e4
% legend('hG','Mu')
% ylabel('Z-score')
% xlabel('Time')
% plot_beautify
% subplot(2,1,2)
% plot(tt,zscore(hg_mu_trialdata(:,87)))
% hold on
% plot(tt,zscore(mu_trialdata(:,87)))
% xlim([tt(2.73e4) tt(2.81e4)]) %also 3.28 to 3.37 e4
% legend('Mu(hG)','Mu')
% ylabel('Z-score')
% xlabel('Time')
% plot_beautify


%% LOOK AT 1/F AND POWER IN STATE 3 VS. 1
%ACTUAL MOTOR CONTROL
% EC210

clc;clear
close all

% loading data
get_data_analyses_EC210
imaging_EC210
%close all

cd('/media/user/Data/ecog_data/ECoG LeapMotion/Raw Data/EC210')


ecog_grid=[];
k=1;
for i=1:16:256
    ecog_grid(k,:) = i:i+15;
    k=k+1;
end
ecog_grid = flipud(fliplr(ecog_grid'));

lfp=zscore(lfp);

%%% OTHER ANALYSES
% get power of LoMU in move, hold and rest states? 
load('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6/20251203/Robot3DArrow/133334/Imagined/Data0001.mat')
Params=TrialData.Params;
filterbank=[];k=1;
for i=9:16
    [b,a]=butter(3,Params.FilterBank(i).fpass/(Fs/2));
    filterbank(k).b=b;
    filterbank(k).a=a;
    filterbank(k).fpass=Params.FilterBank(i).fpass;
    k=k+1;
end

% coz its there at 13hz also 11.5 to 14.5
% bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
%     'HalfPowerFrequency1',4.5,'HalfPowerFrequency2',7.5, ...
%     'SampleRate',Fs);%5.5 to 8.5 

bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',11.5,'HalfPowerFrequency2',14.5, ...
    'SampleRate',Fs);%5.5 to 8.5 

% bpFilt1 = designfilt('bandpassiir','FilterOrder',4, ...
%     'HalfPowerFrequency1',8,'HalfPowerFrequency2',13, ...
%     'SampleRate',Fs);



bpFilt1 = designfilt('lowpassiir', 'FilterOrder', 4, ...
               'HalfPowerFrequency', 3, 'SampleRate', Fs);


%ch= [204:209 219:224];
ch=1:256;

% get mu and hg
mu = [];hg=[];
alp=[];
mu = filtfilt(bpFilt,lfp(:,ch));
mu = abs(hilbert(mu));
%mu = mean(mu,2);
%mu=zscore(mu);

alp = filtfilt(bpFilt1,lfp(:,ch));
alp = abs(hilbert(alp));
%alp = (hilbert(alp));
%alp = mean(alp,2);
%alp=zscore(alp);

tmp_hg=[];
for j=1:8
    tmp = filtfilt(filterbank(j).b,filterbank(j).a,...
        lfp(:,ch));
    tmp = abs(hilbert(tmp));
    tmp_hg = cat(3,tmp_hg,tmp);
end
tmp_hg = squeeze(mean(tmp_hg,3));
hg=tmp_hg;
%hg = squeeze(mean(tmp_hg,2));
%hg=zscore(hg);


% get a sense of the timing of events
trial_times=[];
for i=1:length(trial_timings)
     timings = [trial_timings(i).movement.cue.time];
     trial_times(i,:) = timings;
end

trial_times
diff(trial_times')'
trial_times(2:end,1) - trial_times(1:end-1,3)

% plot
% also extract power spectrum within each signal portion (1/f)
figure;
hold on
plot(lfp_time,smooth(zscore(hg(:,140)),100))
plot(lfp_time,smooth(zscore(mu(:,140)),100))
plot(lfp_time,smooth(zscore(alp(:,140)),100))
legend({'hG','mu','lfo or brd mu'})

mu_ep=[];
hg_ep=[];
alp_ep=[];
kin_ep=[];
osc_clus=[];
stats=[];
pow_freq=[];
ffreq=[];
hold_dur = [];
lfp_epochs={};
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    for j=1:length(timings)
        vline(timings(1),'r') % rest
        vline(timings(2),'y') % hold
        vline(timings(3),'g') % go
    end
    go_time = trial_timings(i).movement.cue(2).time; %anin
    st = go_time-1; % go back 1s into the rest period
    stp = go_time+4.5; % average hold time is 1.7s, go period is 3s.

    hold_dur(i) = trial_timings(i).movement.cue(3).time - ...
        trial_timings(i).movement.cue(2).time;

    index = (kin_time_resample >= st) .* (kin_time_resample<=stp);
    kin_ep(:,i) = kindata_full_length_resampled(logical(index),13);

    index = (lfp_time >= st) .* (lfp_time<=stp);
    mu_ep(:,:,i) = mu(logical(index),:);
    hg_ep(:,:,i) = hg(logical(index),:);
    alp_ep(:,:,i) = alp(logical(index),:);

    % only during the go period or hold period for 1/f
    st = trial_timings(i).movement.cue(2).time; %anin
    %stp = trial_timings(i).movement.cue(3).time; %anin
    stp=st+3; % duration
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = lfp(logical(index),:);
    lfp_epochs{i} = data;

    spectral_peaks=[];
    stats_tmp=[];
    parfor ii=1:size(data,2)
        x = data(:,ii);

        [Pxx,F] = pwelch(x,512,256,512,Fs);
        %[Pxx,F] = pwelch(x,hamming(1000),500,2048,1000);
        pow_freq = [pow_freq;Pxx' ];
        ffreq = [ffreq ;F'];
        idx = logical((F>0) .* (F<=40));
        F1=F(idx);
        F1=log2(F1);
        power_spect = Pxx(idx);
        power_spect = log2(power_spect);
        tb=fitlm(F1,power_spect,'RobustOpts','on');
        stats_tmp = [stats_tmp tb.Coefficients.pValue(2)];
        bhat = tb.Coefficients.Estimate;
        x = [ones(length(F1),1) F1];
        yhat = x*bhat;

        %plot
        % figure;
        % plot(F1,power_spect,'LineWidth',1);
        % hold on
        % plot(F1,yhat,'LineWidth',1);

        % get peaks in power spectrum at specific frequencies
        power_spect = zscore(power_spect - yhat);
        [aa ,bb]=findpeaks(power_spect);
        peak_loc = bb(find(power_spect(bb)>1));
        freqs = 2.^F1(peak_loc);
        pow = power_spect(peak_loc);

        %store
        spectral_peaks(ii).freqs = freqs;
        spectral_peaks(ii).pow = pow;

    end


    % getting oscillation clusters
    if ~isempty(spectral_peaks)
        osc_clus_tmp=[];
        for f=2:40
            ff = [f-1 f+1];
            tmp=0;ch_tmp=[];
            for j=1:length(spectral_peaks)
                freqs = spectral_peaks(j).freqs;
                for k=1:length(freqs)
                    if ff(1) <= freqs(k)  && freqs(k) <= ff(2)
                        tmp=tmp+1;
                        ch_tmp = [ch_tmp j];
                    end
                end
            end
            osc_clus_tmp = [osc_clus_tmp tmp];
        end
        osc_clus = [osc_clus;osc_clus_tmp];
    end

end


%save lfp_epochs_holdState lfp_epochs Fs bad_chI -v7.3

% plot oscillation clusters
f=2:40;
figure;
hold on
plot(f,osc_clus/sum(bad_chI),'Color',[.5 .5 .5 .5],'LineWidth',.5)
plot(f,mean(osc_clus,1)/sum(bad_chI),'b','LineWidth',2)
xlabel('Freq.')
ylabel('Prop of channels')
plot_beautify
title('1/f sig.')

% plot power spectrum
figure;
hold on
plot(ffreq(1,:),log10(pow_freq'),'Color',[.5 .5 .5 .5])
plot(ffreq(1,:),log10(mean(pow_freq,1)),'k','LineWidth',2)
xlim([0 200])

% get all the electrodes with peak between 8.0Hz and 10Hz
ch_idx=[];
for i=1:length(spectral_peaks)
    if sum(i==bad_ch)==0
        f = spectral_peaks(i).freqs;
        if sum( (f>=5) .* (f<=8) ) >= 1
            ch_idx=[ch_idx i];
        end
    end
end
length(ch_idx)/sum(bad_chI)
I = zeros(256,1);
I(ch_idx)=1;
%ecog_grid = TrialData.Params.ChMap
figure;imagesc(I(ecog_grid))
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'rh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
I = logical(I);
e_h = el_add(elecmatrix([I],:), 'color', 'b', 'msize',8);


m = mean(mu_ep(1:254*2,:,:),1);
s = std(mu_ep(1:254*2,:,:),1);
mu_ep = (mu_ep-m)./s;

m = mean(hg_ep(1:254*2,:,:),1);
s = std(hg_ep(1:254*2,:,:),1);
hg_ep = (hg_ep-m)./s;

m = mean(alp_ep(1:254*2,:,:),1);
s = std(alp_ep(1:254*2,:,:),1);
alp_ep = (alp_ep-m)./s;


% getting average hG power over grid 
dur = diff(trial_times')';
hold_dur1 = round(Fs*hold_dur');% in samples, duration of hold
hg_pow=[];
pow_s1=[];
pow_s2=[];
pow_s3=[];
aa=[];len=[];
for i=1:length(hold_dur1)
    %tmp = squeeze(mu_ep(:,:,i)); 
    tmp = squeeze(hg_ep(:,:,i)); 
    % first 1s or 508 samples is rest (baseline)
    %idx = 509: (509+hold_dur1(i));
    idx = (509+hold_dur1(i)):size(tmp,1);
    %hg_pow(:,i) = mean(tmp(idx,:),1);
    hg_pow(:,i) = mean(tmp(idx,:));
    aa=[aa;tmp(idx,:)];
    len=[len;length(idx)];

    
    % states 1,2,3, mu
    tmp = squeeze(mu_ep(:,:,i)); 
    %tmp = squeeze(abs(alp_ep(:,:,i))); 
    idx=1:508;
    pow_s1(:,i) = mean(tmp(idx,:),1);
    
    idx = 508 + (1:hold_dur1(i));
    pow_s2(:,i) = mean(tmp(idx,:),1);
    
    idx = (508 + hold_dur1(i)):size(tmp,1);
    pow_s3(:,i) = mean(tmp(idx,:),1);
end

% 
% cd('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves')
% save EC210_Mu_Pow pow_s1 pow_s2 pow_s3 bad_chI -v7.3


pow_s1a = mean(pow_s1,2);
pow_s2a = mean(pow_s2,2);
pow_s3a = mean(pow_s3,2);
figure;
hold on
boxplot([pow_s1a pow_s2a pow_s3a])
hline(0,'--r')
xticks([1:3])
xticklabels({'Rest','Hold','Move'})
ylim([-2 2])
plot_beautify
ylabel('Z-score relative to rest')
xlim([1.5 3.5])
title('EC 210 Mu power')

% plotting mu power
val=pow_s2a-pow_s3a;
%val=pow_s2a;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'rh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*4;    
    if ms>=0.0 && bad_chI(j)
        e_h = el_add(elecmatrix(j,:), 'color', 'b','msize',abs(ms));
    % elseif ms<0 && bad_chI(j)
    %     e_h = el_add(elecmatrix(j,:), 'color', 'b','msize',abs(ms));
    % end
    end
end
set(gcf,'Color','w')
title('EC 210 Mu power (hold-move)')
sum(val(bad_chI)>0)/sum(bad_chI)

% hg power
tmp = mean(hg_pow,2);
figure;
imagesc(tmp(ecog_grid))
% plot on grid
val=tmp;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'rh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*10;
    c='b';
    if ms>0.0
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end

% plotting PCs first
[coeff,score,latent]=pca(aa);
tmp=coeff(:,2);
figure;
imagesc(tmp(ecog_grid))
% plot on grid
val=tmp;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'rh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = (val(j)*60);    
    if ms>=0
        c='r';
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    else
        c='b';
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end



% ERPs
figure;
hold on
ch=91;
hg_ep1 = squeeze((hg_ep(:,ch,:)));
alp_ep1 = squeeze((alp_ep(:,ch,:)));
mu_ep1 = squeeze((mu_ep(:,ch,:)));
tt=-1:(1/Fs):4.5;
if length(tt)>size(alp_ep1,1)
    tt=tt(1:end-1);
end
plot(tt,mean(hg_ep1,2),'b','LineWidth',1)
%plot(tt,mean(mu_ep1,2),'r','LineWidth',1)
plot(tt,mean(alp_ep1,2),'k','LineWidth',1)
vline([0 1.7])
hline(0)
xlim([-1 4.5])
legend({'hG','narrow beta','beta'})
xlabel('Time (s)')
ylabel('Z score')
plot_beautify
axis tight


% plotting hG and LFOs for a few channel ERPs
figure;
ch=92;
% plot hG
subplot(2,1,1)
hg_ep1 = squeeze((hg_ep(:,ch,:)));
m = mean(hg_ep1,2);
mb = sort(bootstrp(1000,@mean,hg_ep1'));
[fillhandle,msg]=jbfill(tt,(mb(25,:)),(mb(975,:))...
        ,[0.2 0.2 0.8],[0.2 0.2 0.8],1,.25);
hold on
plot(tt,m,'Color','b','LineWidth',1)
xlim([-1 4.5])
ylim([-1 4])
xticks(-1:1:4)
hline(0,'--r')
vline([0 1.7],'--k')
subplot(2,1,2)
alp_ep1 = squeeze((alp_ep(:,ch,:))); 
m = mean(alp_ep1,2);
mb = sort(bootstrp(1000,@mean,alp_ep1'));
[fillhandle,msg]=jbfill(tt,(mb(25,:)),(mb(975,:))...
        ,[0.2 0.2 0.8],[0.2 0.2 0.8],1,.25);
hold on
plot(tt,m,'Color','b','LineWidth',1)
xlim([-1 4.5])
ylim([-1 4.75])
xticks(-1:1:4)
hline(0,'--r')
vline([0 1.7],'--k')


% plotting mu ERPs for a few channels 
figure;
ch=[156:158];
%ch=92;
% plot mu
subplot(2,1,1)
mu_ep1 = squeeze((mu_ep(:,ch,:)));
mu_ep1 = mu_ep1(:,:);
m = mean(mu_ep1,2);
mb = sort(bootstrp(1000,@mean,mu_ep1'));
[fillhandle,msg]=jbfill(tt,(mb(25,:)),(mb(975,:))...
        ,[0.2 0.2 0.8],[0.2 0.2 0.8],1,.25);
hold on
plot(tt,m,'Color','b','LineWidth',1)
xlim([-1 4.0])
ylim([-3 3])
xticks(-1:1:4)
hline(0,'--r')
vline([0 1.7],'--k')
plot_beautify
yticks(-3:1:3)

ch=[252 236 220 ];
subplot(2,1,2)
mu_ep1 = squeeze((mu_ep(:,ch,:)));
mu_ep1 = mu_ep1(:,:);
m = mean(mu_ep1,2);
mb = sort(bootstrp(1000,@mean,mu_ep1'));
[fillhandle,msg]=jbfill(tt,(mb(25,:)),(mb(975,:))...
        ,[0.2 0.2 0.8],[0.2 0.2 0.8],1,.25);
hold on
plot(tt,m,'Color','b','LineWidth',1)
xlim([-1 4.0])
ylim([-3.1 3])
xticks(-1:1:4)
hline(0,'--r')
vline([0 1.7],'--k')
plot_beautify
yticks(-3:1:3)

close all




%%%% MU TRAVELING WAVE ANALYSES
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',4.5,'HalfPowerFrequency2',7.5, ...
    'SampleRate',Fs); %11.5 to 14.5 for 13hz center freq else 4.5 to 7.5
% bpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
%                'HalfPowerFrequency', 3, 'SampleRate', Fs);
hGFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',Fs);

ch=1:256;
%ch=129:256;
%bad_ch_orig = bad_ch;
%ecog_grid_orig = ecog_grid;
%bad_ch = bad_ch(bad_ch>128);
%ecog_grid=ecog_grid(:,1:8);
%bad_chI=bad_chI(129:end);

hg = filtfilt(hGFilt,zscore(lfp(:,ch)));
hg = abs(hilbert(hg));
hg_mu = filtfilt(bpFilt,hg);
hg_mu  = hilbert(hg_mu);

mu_signal = filtfilt(bpFilt,zscore(lfp(:,ch)));
mu_wave = hilbert(mu_signal);
mu_pow = abs(mu_wave);
%mu_wave(:,bad_ch) = 1e-8*randn(size(mu_wave(:,bad_ch)));


% mask
mask = bad_chI(ecog_grid);

dcyc_move = [];
dcyc_hold = [];
wave_f = [];
wave_dur = [];
mu_pow_waves=[];
mu_pow_non_waves=[];
hold_mu={};
hold_wave_len=[];
stats={};
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    % for j=1:length(timings)
    %     vline(timings(1),'r') % rest
    %     vline(timings(2),'y') % hold
    %     vline(timings(3),'g') % go
    % end


    %%%% HOLD PERIOD %%%%%%
    st = trial_timings(i).movement.cue(2).time; %anin
    %st=st-0.5;
    stp=st+3.0;
    %st = st-0.5;
    %stp = trial_timings(i).movement.cue(2).time; %anin
    % if stp-st > 3
    %     stp=st+3;
    % end
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = mu_wave(logical(index),:); % hilbert of mu
    data_pow = mu_pow(logical(index),:); %mu amplitude
    hg_mu_data = hg_mu(logical(index),:); %hilbert of hg mu

    % downsample to 50Hz
    tx = (1/Fs)*[0:size(data,1)-1];
    df = resample(data,tx,50); %hilbert of mu
    df_pow = resample(data_pow,tx,50); %mu amplitude
    hg_mu_data = resample(hg_mu_data,tx,50); %hilbert of hg mu
    hold_mu{i} = df;

    % detect waves based on spatiotemporally stable phase gradients
    planar_val_time=[];
    parfor t=1:size(df,1)
        % estimate planar waves across mini grid
        tmp = df(t,:);
        %tmp(bad_ch)= NaN + 1i*NaN;
        xph = tmp(ecog_grid);
        [planar_val,aa,bb] = planar_stats_muller(xph);
        planar_val(mask==0) = NaN +1i*NaN;
        planar_val_time(t,:,:) = planar_val;
    end

    stab=[];
    for k=2:size(planar_val_time,1)
        xt = planar_val_time(k,:,:);xt=xt(:);
        xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
        stab(k-1) = - nanmean(abs(xt - xtm1));
    end
    stab1 = zscore(stab(1:end));
    [out,st,stp] = wave_stability_detect(stab1,0,3);
    t = length(stab1) * 20/1e3;
    ff1 = length(out)/t; % frequency/s
    d = mean(out) * 20/1e3; %duration in s
    dcyc=ff1*d;
    dcyc_hold =  [dcyc_hold dcyc];
    wave_f(i) = ff1;
    wave_dur(i) = d;
    hold_wave_len = [hold_wave_len sum(out)];

    %%%% get mu power and plv within wave periods
    tmp={};tmp_mu={};I=ones(length(stab1)+1,1);
    tmp_hg_mu={};
    for k=1:length(st)
        tmp{k} = df_pow(st(k):stp(k),bad_chI); %mu amplitude
        tmp_mu{k} = df(st(k):stp(k),bad_chI); %hilbert of mu
        tmp_hg_mu{k} = hg_mu_data(st(k):stp(k),bad_chI); %hilbert of hg mu
        I(st(k):stp(k))=0;
    end
    % power
    tmp = cell2mat(tmp');
    mu_pow_waves = [mu_pow_waves ;nanmean(tmp,1)];

    %plv
    tmp_mu = angle(cell2mat(tmp_mu'));
    tmp_hg_mu = angle(cell2mat(tmp_hg_mu'));
    res_wave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    stats(i).plv_wave = res_wave;


    %%%% get mu power within non wave periods
    I = logical(I);
    % power
    tmp_nonwave = df_pow(I,bad_chI);
    mu_pow_non_waves = [mu_pow_non_waves ;nanmean(tmp_nonwave,1)];
    % plv
    tmp_mu = angle(df(I,bad_chI));
    tmp_hg_mu = angle(hg_mu_data(I,bad_chI));
    res_nonwave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    stats(i).plv_nonwave = res_nonwave;




    %%%%% MOVE PERIOD %%%%%%
    st = trial_timings(i).movement.cue(3).time; %anin
    st=st+0.5;
    stp = st+3;
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = mu_wave(logical(index),:);

    % downsample to 50Hz
    tx = (1/Fs)*[0:size(data,1)-1];
    df = resample(data,tx,50);

    % detect waves based on spatiotemporally stable phase gradients
    planar_val_time=[];
    parfor t=1:size(df,1)
        % estimate planar waves across mini grid
        tmp = df(t,:);
        %tmp(bad_ch)= NaN + 1i*NaN;
        xph = tmp(ecog_grid);
        [planar_val,aa,bb] = planar_stats_muller(xph);
        planar_val(mask==0) = NaN +1i*NaN;
        planar_val_time(t,:,:) = planar_val;
    end

    stab=[];
    for k=2:size(planar_val_time,1)
        xt = planar_val_time(k,:,:);xt=xt(:);
        xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
        stab(k-1) = - nanmean(abs(xt - xtm1));
    end
    stab1 = zscore(stab(1:end));
    [out,st,stp] = wave_stability_detect(stab1,0,3);
    t = length(stab1) * 20/1e3;
    ff1 = length(out)/t; % frequency/s
    d = mean(out) * 20/1e3; %duration in s
    dcyc=ff1*d;
    dcyc_move =  [dcyc_move dcyc];
end

figure;
boxplot([ dcyc_hold(:) dcyc_move(:)])
[p,h] = signrank(dcyc_hold,dcyc_move);

figure;
boxplot([mean(mu_pow_waves,2) mean(mu_pow_non_waves,2)])
p=signrank(mean(mu_pow_waves,2)', mean(mu_pow_non_waves,2)');
xticks(1:2)
xticklabels({'Wave','Non wave'})
ylabel('Mu power')
title(['pval of ' num2str(p)])
plot_beautify

res = get_plv_stats_intact(stats,1);
figure;boxplot(res(:,1)-res(:,2));hline(0)


% null statistics for the duration of wave events in the real data
stat = sum(hold_wave_len);
boot=[];
for iter=1:5
    disp(['Processing null iteration ' num2str(iter)])
    %hold_mu_shuff = full_spatiotemporal_shuffle(hold_mu);
    %hold_mu_shuff = temporal_shuffle_complex_mu(hold_mu); %GOAT
    hold_mu_shuff = temporal_shuffle_all_trials_no_replace(hold_mu);
    %hold_mu_shuff = spatiotemporal_shuffle_complex_mu(hold_mu);
    hold_wave_len_tmp=[];
    parfor j=1:length(hold_mu_shuff)
        df = hold_mu_shuff{j};
        % detect waves based on spatiotemporally stable phase gradients
        planar_val_time=[];
        for t=1:size(df,1)
            % estimate planar waves across grid
            tmp = df(t,:);
            tmp(bad_ch)= NaN + 1i*NaN;
            xph = tmp(ecog_grid);
            %[planar_val,aa,bb] = planar_stats_muller_intact(xph,mask);
            [planar_val,aa,bb] = planar_stats_muller(xph);
            planar_val(mask==0) = NaN +1i*NaN;
            planar_val_time(t,:,:) = planar_val;
        end
        stab=[];
        for k=2:size(planar_val_time,1)
            xt = planar_val_time(k,:,:);xt=xt(:);
            xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
            stab(k-1) = - nanmean(abs(xt - xtm1));
        end
        stab1 = zscore(stab(1:end));
        [out,st,stp] = wave_stability_detect(stab1,0,3);
        hold_wave_len_tmp(j) = sum(out);
    end
    boot(iter) = sum(hold_wave_len_tmp);
end
(sum(stat)<=boot)/length(boot)
max(1/length(boot),(sum(stat<=boot))/length(boot))


EC210_hold_waves_stats.freq = wave_f;
EC210_hold_waves_stats.dur = wave_dur;
EC210_hold_waves_stats.dcyc = dcyc_hold;
save EC210_hold_waves_stats EC210_hold_waves_stats -v7.3

res_EC210_Mu_hG_plv_waves = res;
res_EC210_mu_pow_waves = mu_pow_waves;
res_EC210_mu_pow_non_waves = mu_pow_non_waves;
save EC210_PAC_MuPower_Waves_HoldPeriod res_EC210_Mu_hG_plv_waves ...
    res_EC210_mu_pow_waves res_EC210_mu_pow_non_waves -v7.3



%%%%%%%


%%%% phase amplitude coupling between the hG and mu at specific task phases
%bpfilt is the one for mu
hGFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',Fs);

% mu 6 or 13 
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',4.5,'HalfPowerFrequency2',7.5, ...
    'SampleRate',Fs); %11.5 to 14.5 for 13hz center freq , 4.5 to 7.5 ow.

% % Example: Low-pass FIR filter for LFO
% bpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
%                'HalfPowerFrequency', 3, 'SampleRate', Fs);



mu = filtfilt(bpFilt,zscore(lfp));
mu = angle(hilbert(mu));

hg = filtfilt(hGFilt,zscore(lfp));
hg = abs(hilbert(hg));
hg_mu = filtfilt(bpFilt,hg);
hg_mu = angle(hilbert(hg_mu));

plv_hold=[];
plv_move=[];
for i=1:length(trial_timings)

    % hold period
    st = trial_timings(i).movement.cue(2).time; %anin
    stp = trial_timings(i).movement.cue(3).time; %anin   
    %st = st+0.5;
    %stp=st+3;
    index = (lfp_time >= st) .* (lfp_time<=stp);
    
    hg1 = hg_mu(logical(index),:);
    % hg1 = hg(logical(index),:);
    % hg1=zscore(hg1);
    % hg_mu = filtfilt(bpFilt,hg1);    
    % hg_mu = angle(hilbert(hg_mu));
    
    mu1 = mu(logical(index),:);
    % mu1=zscore(mu1);
    % mu1=angle(hilbert(mu1));
    
    tmp = circ_mean(mu1-hg1);
    plv_hold(i,:) = tmp;

    % move period
    st = trial_timings(i).movement.cue(3).time; %anin
    stp = st+3;    
    index = (lfp_time >= st) .* (lfp_time<=stp);
    
    hg1 = hg_mu(logical(index),:);
    % hg1 = hg(logical(index),:);
    % hg1=zscore(hg1);
    % hg_mu = filtfilt(bpFilt,hg1);
    % hg_mu = angle(hilbert(hg_mu));
    % 
    mu1 = mu(logical(index),:);
    % mu1=zscore(mu1);
    % mu1=angle(hilbert(mu1));
    % 
    tmp = circ_mean(mu1-hg1);
    plv_move(i,:) = tmp;
end

a = exp(1i*plv_hold);
a = mean(a,1);
a = abs(a);

b = exp(1i*plv_move);
b = mean(b,1);
b = abs(b);

% null hypothesis testing for each channel to see if phases are distributed
% uniformly around zero (means no PAC)
pval_hold=[];pval_move=[];
for i=1:size(plv_hold,2)
    if bad_chI(i)==0
        pval_hold(i)=NaN;
        pval_move(i)=NaN;
    else
        ang = plv_hold(:,i);
        [p,z]=circ_rtest(ang); 
        pval_hold(i) = p;

        ang = plv_move(:,i);
        [p,z]=circ_rtest(ang); 
        pval_move(i) = p;
    end
end
[pfdrh,pval] =fdr(pval_hold(~isnan(pval_hold)),0.05);
sum(pval_hold<=pfdrh)
sig_ch_hold = (pval_hold<=pfdrh);
[pfdrm,pval] =fdr(pval_move(~isnan(pval_move)),0.05);
sum(pval_move<=pfdrm)
sig_ch_move = (pval_move<=pfdrm);
% 
% cd('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves')
% save EC210_sig_ch_Mu_hG_PAC plv_move plv_hold ...
%     pval_hold pval_move sig_ch_hold sig_ch_move bad_chI -v7.3

% plot on brain 
% hold
figure;
val=a;
good_ch = find(bad_chI==1);
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'rh',1,1,1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;
    c='b'; 
    if ms>0.0 && bad_chI(j)==1 && sig_ch_hold(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify
% move
figure;
val=b;
good_ch = find(bad_chI==1);
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'rh',1,1,1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;
    c='b'; 
    if ms>0.0 && bad_chI(j)==1 && sig_ch_move(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify

% box plot of PAC
figure;
boxplot([a(bad_chI)' b(bad_chI)'],'Notch','off')
xticks(1:2)
xticklabels({'Hold','Move'})
[p,h]=signrank(a(bad_chI),b(bad_chI))
title('EC 210')
ylabel('LFO-hG PAC')
plot_beautify
sum((a(bad_chI)' -b(bad_chI)')>0)/sum(bad_chI)

% plot on brain
val=b;
figure;
good_ch = find(bad_chI==1);
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'rh',1,1,1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;
    c='b';
    if ms>0.0 && bad_chI(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify
title('EC 210 mu hG PAC (move)')
sum((b(bad_chI)'- a(bad_chI)')>0)/sum(bad_chI)

%%%% plotting the preferred phase angle relationships in PAC %%%%
a = exp(1i*plv_hold);
a = a(:,bad_chI);
a = mean(a,1);
a = angle(a);
figure;rose(a,25)
plot_beautify
title('Prefrred PAC angle between Mu and hG')

% preferred angles at each electrode
%a = exp(1i*plv_hold(:,bad_chI));
a = exp(1i*plv_hold(:,sig_ch_hold));
a = mean(a,1);
a = angle(a);
pax = plot_phases(a);


%% %% LOOK AT 1/F AND POWER IN STATE 3 VS. 1
%  EC176


clc;clear
close all

% loading data
get_data_analyses_EC176
imaging_EC176
%close all

cd('/media/user/Data/ecog_data/ECoG LeapMotion/Raw Data/EC176_ProcessingForNikhilesh/ecog_data_NN')

lfp=lfp(10e5:end,:);
lfp_time=lfp_time(10e5:end);

ecog_grid=[];
k=1;
for i=1:16:256
    ecog_grid(k,:) = i:i+15;
    k=k+1;
end
ecog_grid = flipud(ecog_grid);

%%% OTHER ANALYSES
% get power of LoMU in move, hold and rest states? 
load('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6/20251203/Robot3DArrow/133334/Imagined/Data0001.mat')
Params=TrialData.Params;
filterbank=[];k=1;
for i=9:16
    [b,a]=butter(3,Params.FilterBank(i).fpass/(Fs/2));
    filterbank(k).b=b;
    filterbank(k).a=a;
    filterbank(k).fpass=Params.FilterBank(i).fpass;
    k=k+1;
end


% if center freq is 16, then 14.5 to 17.5? 
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',14.5,'HalfPowerFrequency2',17.5, ...
    'SampleRate',Fs);

bpFilt1 = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',13,'HalfPowerFrequency2',30, ...
    'SampleRate',Fs);


%ch= [204:209 219:224];
ch=1:256;

% get mu and hg
mu = [];hg=[];
alp=[];
mu = filtfilt(bpFilt,lfp(:,ch));
mu = abs(hilbert(mu));
%mu = mean(mu,2);
%mu=zscore(mu);

alp = filtfilt(bpFilt1,lfp(:,ch));
alp = abs(hilbert(alp));
%alp = mean(alp,2);
%alp=zscore(alp);

tmp_hg=[];
parfor j=1:8
    tmp = filtfilt(filterbank(j).b,filterbank(j).a,...
        lfp(:,ch));
    tmp = abs(hilbert(tmp));
    tmp_hg(j,:,:) = (tmp);
end
tmp_hg = squeeze(mean(tmp_hg,1));
hg=tmp_hg;
%hg = squeeze(mean(tmp_hg,2));
%hg=zscore(hg);


% get a sense of the timing of events
trial_times=[];
for i=1:length(trial_timings)
     timings = [trial_timings(i).movement.cue.time];
     trial_times(i,:) = timings;
end

trial_times
diff(trial_times')'
trial_times(2:end,1) - trial_times(1:end-1,3)

% plot
% also extract power spectrum within each signal portion (1/f)
figure;
hold on
plot(lfp_time,smooth(zscore(hg(:,247)),100))
plot(lfp_time,smooth(zscore(mu(:,247)),100))
legend({'hG','mu'})

mu_ep=[];
hg_ep=[];
alp_ep=[];
kin_ep=[];
osc_clus=[];
stats=[];
pow_freq=[];
ffreq=[];
hold_dur = [];
pow_move_trial=[];
pow_hold_trial=[];
lfp_epochs={};
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    for j=1:length(timings)
        vline(timings(1),'r') % rest
        vline(timings(2),'y') % hold
        vline(timings(3),'g') % go
    end
    go_time = trial_timings(i).movement.cue(2).time; %anin
    st = go_time-1; % go back 1s into the rest period
    stp = go_time+7; % average hold time is 1.7s, go period is 3s.

    hold_dur(i) = trial_timings(i).movement.cue(3).time - ...
        trial_timings(i).movement.cue(2).time;

    index = (kin_time_resample >= st) .* (kin_time_resample<=stp);
    kin_ep(:,i) = kindata_full_length_resampled(logical(index),13);

    index = (lfp_time >= st) .* (lfp_time<=stp);
    mu_ep(:,:,i) = mu(logical(index),:);
    hg_ep(:,:,i) = hg(logical(index),:);
    alp_ep(:,:,i) = alp(logical(index),:);

    % only during the go period or hold period for 1/f
    st = trial_timings(i).movement.cue(2).time; %anin
    stp = trial_timings(i).movement.cue(3).time; %anin
    %stp=st+3; % duration
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = lfp(logical(index),:);

    lfp_epochs{i}=data;

    spectral_peaks=[];
    stats_tmp=[];
    parfor ii=1:size(data,2)
        x = data(:,ii);

        [Pxx,F] = pwelch(x,512,256,512,Fs);
        %[Pxx,F] = pwelch(x,hamming(1000),500,2048,1000);
        if bad_chI(ii)
            pow_freq = [pow_freq;Pxx' ];
            ffreq = [ffreq ;F'];
        end
        idx = logical((F>=2) .* (F<=40));
        F1=F(idx);
        F1=log2(F1);
        power_spect = Pxx(idx);
        power_spect = log2(power_spect);
        tb=fitlm(F1,power_spect,'RobustOpts','on');
        stats_tmp = [stats_tmp tb.Coefficients.pValue(2)];
        bhat = tb.Coefficients.Estimate;
        x = [ones(length(F1),1) F1];
        yhat = x*bhat;

        %plot
        % figure;
        % plot(F1,power_spect,'LineWidth',1);
        % hold on
        % plot(F1,yhat,'LineWidth',1);

        % get peaks in power spectrum at specific frequencies
        power_spect = zscore(power_spect - yhat);
        [aa ,bb]=findpeaks(power_spect);
        peak_loc = bb(find(power_spect(bb)>1));
        freqs = 2.^F1(peak_loc);
        pow = power_spect(peak_loc);

        %store
        spectral_peaks(ii).freqs = freqs;
        spectral_peaks(ii).pow = pow;

    end


    % getting oscillation clusters
    if ~isempty(spectral_peaks)
        osc_clus_tmp=[];
        for f=2:40
            ff = [f-1 f+1];
            tmp=0;ch_tmp=[];
            for j=1:length(spectral_peaks)
                if bad_chI(j)
                    freqs = spectral_peaks(j).freqs;
                    for k=1:length(freqs)
                        if ff(1) <= freqs(k)  && freqs(k) <= ff(2)
                            tmp=tmp+1;
                            ch_tmp = [ch_tmp j];
                        end
                    end
                end
            end
            osc_clus_tmp = [osc_clus_tmp tmp];
        end
        osc_clus = [osc_clus;osc_clus_tmp];
    end

    % power spectrum on hold vs. move periods
    st = trial_timings(i).movement.cue(2).time; %anin
    stp = trial_timings(i).movement.cue(3).time; %anin    
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = lfp(logical(index),:);
    pow_hold=[];
    parfor ii=1:size(data,2)
        x = data(:,ii);
        [Pxx,F] = pwelch(x,512,256,512,Fs);        
        if bad_chI(ii)
            pow_hold = [pow_hold;Pxx' ];            
        end
    end
    pow_hold_trial(i,:) = mean(log(pow_hold),1);

    st = trial_timings(i).movement.cue(3).time; %anin
    stp = st+3;
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = lfp(logical(index),:);
    pow_move=[];
    parfor ii=1:size(data,2)
        x = data(:,ii);
        [Pxx,F] = pwelch(x,512,256,512,Fs);        
        if bad_chI(ii)
            pow_move = [pow_move;Pxx' ];            
        end
    end
    pow_move_trial(i,:) = mean(log(pow_move),1);


end

%save lfp_epochs_holdState lfp_epochs Fs bad_chI -v7.3

% plot move and hold power spectra
figure;hold on
plot(ffreq(1,:),mean(pow_move_trial,1))
plot(ffreq(1,:),mean(pow_hold_trial,1))
legend('Move','Hold')
figure;
plot(ffreq(1,:),mean(pow_hold_trial,1)-mean(pow_move_trial,1))

% plot oscillation clusters
f=2:40;
figure;
hold on
plot(f,osc_clus/sum(bad_chI),'Color',[.5 .5 .5 .5],'LineWidth',.5)
plot(f,mean(osc_clus,1)/sum(bad_chI),'b','LineWidth',2)
xlabel('Freq.')
ylabel('Prop of channels')
plot_beautify
title('1/f sig.')

% plot power spectrum
figure;
hold on
plot(ffreq(1,:),log(pow_freq'),'Color',[.5 .5 .5 .5])
plot(ffreq(1,:),(mean(log(pow_freq),1)),'k','LineWidth',2)
xlim([0 200])

% get all the electrodes with peak between 8.0Hz and 10Hz
ch_idx=[];
for i=1:length(spectral_peaks)
    if sum(i==bad_ch)==0
        f = spectral_peaks(i).freqs;
        if sum( (f>=13) .* (f<=18) ) >= 1
            ch_idx=[ch_idx i];
        end
    end
end
length(ch_idx)/sum(bad_chI)
I = zeros(256,1);
I(ch_idx)=1;
%ecog_grid = TrialData.Params.ChMap
figure;imagesc(I(ecog_grid))
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
I = logical(I);
e_h = el_add(elecmatrix([I],:), 'color', 'b', 'msize',8);


m = mean(mu_ep(1:254*2,:,:),1);
s = std(mu_ep(1:254*2,:,:),1);
mu_ep = (mu_ep-m)./s;

m = mean(hg_ep(1:254*2,:,:),1);
s = std(hg_ep(1:254*2,:,:),1);
hg_ep = (hg_ep-m)./s;

m = mean(alp_ep(1:254*2,:,:),1);
s = std(alp_ep(1:254*2,:,:),1);
alp_ep = (alp_ep-m)./s;


% getting average hG power over grid 
dur = diff(trial_times')';
hold_dur1 = round(Fs*hold_dur');% in samples, duration of hold
hg_pow=[];
pow_s1=[];
pow_s2=[];
pow_s3=[];
aa=[];len=[];
for i=1:length(hold_dur1)
    %tmp = squeeze(mu_ep(:,:,i)); 
    tmp = squeeze(hg_ep(:,:,i)); 
    % first 1s or 508 samples is rest (baseline)
    %idx = 509: (509+hold_dur1(i));
    idx = (509+hold_dur1(i)):size(tmp,1);
    %hg_pow(:,i) = mean(tmp(idx,:),1);
    hg_pow(:,i) = mean(tmp(idx,:));
    aa=[aa;tmp(idx,:)];
    len=[len;length(idx)];

    
    % states 1,2,3, mu
    tmp = squeeze(mu_ep(:,:,i)); 
    idx=1:508;
    pow_s1(:,i) = mean(tmp(idx,:),1);
    
    idx = 508 + (1:hold_dur1(i));
    pow_s2(:,i) = mean(tmp(idx,:),1);
    
    idx = (508 + hold_dur1(i)):size(tmp,1);
    pow_s3(:,i) = mean(tmp(idx,:),1);
end




pow_s1a = mean(pow_s1,2);
pow_s2a = mean(pow_s2,2);
pow_s3a = mean(pow_s3,2);
figure;
hold on
boxplot([pow_s1a pow_s2a pow_s3a])
hline(0,'--r')
xticks([1:3])
xticklabels({'Rest','Hold','Move'})
ylim([-1 1])
plot_beautify
ylabel('Z-score relative to rest')
xlim([1.5 3.5])
title('EC 176 Mu power')

% cd('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves')
% save EC176_Mu_Pow pow_s1 pow_s2 pow_s3 bad_chI -v7.3

% plotting mu power
val=pow_s2a-pow_s3a;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
good_ch=find(bad_chI==1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;    
    if ms>=0.0 && bad_chI(j)
        e_h = el_add(elecmatrix(j,:), 'color', 'b','msize',abs(ms));
    % elseif ms<0 && bad_chI(j)
    %     e_h = el_add(elecmatrix(j,:), 'color', 'b','msize',abs(ms));
    % end
    end
end
set(gcf,'Color','w')
title('EC 176 Mu power (hold-move)')
sum(val(bad_chI)>0)/sum(bad_chI)

% plotting hG power
tmp = mean(hg_pow,2);
%tmp = pow_s2a;
figure;
imagesc(tmp(ecog_grid))
% plot on grid
val=tmp;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*10;
    c='b';
    if ms>0.0 && bad_chI(j)
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end

% plotting PCs first
[coeff,score,latent]=pca(aa);
tmp=coeff(:,2);
figure;
imagesc(tmp(ecog_grid))
% plot on grid
val=tmp;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([1:256],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = (val(j)*60);    
    if ms>=0
        c='r';
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    else
        c='b';
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end



% ERPs
figure;
hold on
ch=106;
hg_ep1 = squeeze((hg_ep(:,ch,:)));
alp_ep1 = squeeze((alp_ep(:,ch,:)));
mu_ep1 = squeeze((mu_ep(:,ch,:)));
tt=-1:(1/Fs):7;
if length(tt)>size(alp_ep1,1)
    tt=tt(1:end-1);
end
plot(tt,mean(hg_ep1,2),'b','LineWidth',1)
plot(tt,mean(mu_ep1,2),'r','LineWidth',1)
plot(tt,mean(alp_ep1,2),'k','LineWidth',1)
vline([0 4])
hline(0)
xlim([-1 7])
legend({'hG','narrow beta','beta'})
xlabel('Time (s)')
ylabel('Z score')
plot_beautify
axis tight


close all




%%%% MU TRAVELING WAVE ANALYSES
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',14.5,'HalfPowerFrequency2',17.5, ...
    'SampleRate',Fs);
% bpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
%                'HalfPowerFrequency', 3, 'SampleRate', Fs);
% bpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
%                'HalfPowerFrequency', 3, 'SampleRate', Fs);
hGFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',Fs);

ch=1:256;

hg = filtfilt(hGFilt,zscore(lfp(:,ch)));
hg = abs(hilbert(hg));
hg_mu = filtfilt(bpFilt,hg);
hg_mu  = hilbert(hg_mu);

mu_signal = filtfilt(bpFilt,zscore(lfp(:,ch)));
mu_wave = hilbert(mu_signal);
mu_pow = abs(mu_wave);
%mu_wave(:,bad_ch) = 1e-8*randn(size(mu_wave(:,bad_ch)));


% mask
mask = bad_chI(ecog_grid);

dcyc_move = [];
dcyc_hold = [];
wave_f = [];
wave_dur = [];
mu_pow_waves=[];
mu_pow_non_waves=[];
stats={};
hold_wave_len=[];
hold_mu={};
for i=1:length(trial_timings)
    timings = [trial_timings(i).movement.cue.time];
    % for j=1:length(timings)
    %     vline(timings(1),'r') % rest
    %     vline(timings(2),'y') % hold
    %     vline(timings(3),'g') % go
    % end


    %%%% HOLD PERIOD %%%%%%
    st = trial_timings(i).movement.cue(2).time; %anin
    st = st+0.5;
    %stp=st+2.5;
    stp = trial_timings(i).movement.cue(3).time; %anin
    % if stp-st > 3
    %     stp=st+3;
    % end
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = mu_wave(logical(index),:); % hilbert of mu
    data_pow = mu_pow(logical(index),:); %mu amplitude
    hg_mu_data = hg_mu(logical(index),:); %hilbert of hg mu

    % downsample to 50Hz
    tx = (1/Fs)*[0:size(data,1)-1];
    df = resample(data,tx,50); %hilbert of mu
    df_pow = resample(data_pow,tx,50); %mu amplitude
    hg_mu_data = resample(hg_mu_data,tx,50); %hilbert of hg mu
    hold_mu{i} = df;

    % detect waves based on spatiotemporally stable phase gradients
    planar_val_time=[];
    parfor t=1:size(df,1)
        % estimate planar waves across mini grid
        tmp = df(t,:);
        %tmp(bad_ch)= NaN + 1i*NaN;
        xph = tmp(ecog_grid);
        %[planar_val,aa,bb] = planar_stats_muller_intact(xph,mask);
        [planar_val,aa,bb] = planar_stats_muller(xph);
        %planar_val(mask==0) = NaN +1i*NaN;
        planar_val_time(t,:,:) = planar_val;
    end

    stab=[];
    for k=2:size(planar_val_time,1)
        xt = planar_val_time(k,:,:);xt=xt(:);
        xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
        stab(k-1) = - nanmean(abs(xt - xtm1));
    end
    stab1 = zscore(stab(1:end));
    [out,st,stp] = wave_stability_detect(stab1,0,3);
    t = length(stab1) * 20/1e3;
    ff1 = length(out)/t; % frequency/s
    d = mean(out) * 20/1e3; %duration in s
    dcyc=ff1*d;
    dcyc_hold =  [dcyc_hold dcyc];
    wave_f(i) = ff1;
    wave_dur(i) = d;
    hold_wave_len = [hold_wave_len; sum(out)];

    %%%% get mu power and plv within wave periods
    tmp={};tmp_mu={};I=ones(length(stab1)+1,1);
    tmp_hg_mu={};
    for k=1:length(st)
        tmp{k} = df_pow(st(k):stp(k),bad_chI); %mu amplitude
        tmp_mu{k} = df(st(k):stp(k),bad_chI); %hilbert of mu
        tmp_hg_mu{k} = hg_mu_data(st(k):stp(k),bad_chI); %hilbert of hg mu
        I(st(k):stp(k))=0;
    end
    % power
    tmp = cell2mat(tmp');
    mu_pow_waves = [mu_pow_waves ;nanmean(tmp,1)];

    %plv
    tmp_mu = angle(cell2mat(tmp_mu'));
    tmp_hg_mu = angle(cell2mat(tmp_hg_mu'));
    res_wave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    stats(i).plv_wave = res_wave;


    %%%% get mu power within non wave periods
    I = logical(I);
    % power
    tmp_nonwave = df_pow(I,bad_chI);
    mu_pow_non_waves = [mu_pow_non_waves ;nanmean(tmp_nonwave,1)];
    % plv
    tmp_mu = angle(df(I,bad_chI));
    tmp_hg_mu = angle(hg_mu_data(I,bad_chI));
    res_nonwave = (exp(1i .* (tmp_mu - tmp_hg_mu)));
    stats(i).plv_nonwave = res_nonwave;




    %%%%% MOVE PERIOD %%%%%%
    st = trial_timings(i).movement.cue(3).time; %anin
    st=st+0.5;
    stp = st+3;
    index = (lfp_time >= st) .* (lfp_time<=stp);
    data = mu_wave(logical(index),:);

    % downsample to 50Hz
    tx = (1/Fs)*[0:size(data,1)-1];
    df = resample(data,tx,50);

    % detect waves based on spatiotemporally stable phase gradients
    planar_val_time=[];
    parfor t=1:size(df,1)
        % estimate planar waves across mini grid
        tmp = df(t,:);
        %tmp(bad_ch)= NaN + 1i*NaN;
        xph = tmp(ecog_grid);
        %[planar_val,aa,bb] = planar_stats_muller_intact(xph,mask);
        [planar_val,aa,bb] = planar_stats_muller(xph);
        %planar_val(mask==0) = NaN +1i*NaN;
        planar_val_time(t,:,:) = planar_val;
    end

    stab=[];
    for k=2:size(planar_val_time,1)
        xt = planar_val_time(k,:,:);xt=xt(:);
        xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
        stab(k-1) = - nanmean(abs(xt - xtm1));
    end
    stab1 = zscore(stab(1:end));
    [out,st,stp] = wave_stability_detect(stab1,0,3);
    t = length(stab1) * 20/1e3;
    ff1 = length(out)/t; % frequency/s
    d = mean(out) * 20/1e3; %duration in s
    dcyc=ff1*d;
    dcyc_move =  [dcyc_move dcyc];
end

figure;
boxplot([ dcyc_hold(:) dcyc_move(:)])
[p,h] = signrank(dcyc_hold,dcyc_move);

figure;
boxplot([mean(mu_pow_waves,2) mean(mu_pow_non_waves,2)])
p=signrank(mean(mu_pow_waves,2)', mean(mu_pow_non_waves,2)');
xticks(1:2)
xticklabels({'Wave','Non wave'})
ylabel('Mu power')
title(['pval of ' num2str(p)])
plot_beautify

res = get_plv_stats_intact(stats);
figure;boxplot(res(:,1)-res(:,2));hline(0)



% null statistics for the duration of wave events in the real data
stat = sum(hold_wave_len);
boot=[];
for iter=6:50
    disp(['Processing null iteration ' num2str(iter)])
    %hold_mu_shuff = full_spatiotemporal_shuffle(hold_mu);
    %hold_mu_shuff = temporal_shuffle_complex_mu(hold_mu); %GOAT
    hold_mu_shuff = temporal_shuffle_all_trials_no_replace(hold_mu);
    %hold_mu_shuff = spatiotemporal_shuffle_complex_mu(hold_mu);
    hold_wave_len_tmp=[];
    parfor j=1:length(hold_mu_shuff)
        df = hold_mu_shuff{j};
        % detect waves based on spatiotemporally stable phase gradients
        planar_val_time=[];
        for t=1:size(df,1)
            % estimate planar waves across grid
            tmp = df(t,:);
            tmp(bad_ch)= NaN + 1i*NaN;
            xph = tmp(ecog_grid);
            %[planar_val,aa,bb] = planar_stats_muller_intact(xph,mask);
            [planar_val,aa,bb] = planar_stats_muller(xph);
            planar_val(mask==0) = NaN +1i*NaN;
            planar_val_time(t,:,:) = planar_val;
        end
        stab=[];
        for k=2:size(planar_val_time,1)
            xt = planar_val_time(k,:,:);xt=xt(:);
            xtm1 = planar_val_time(k-1,:,:);xtm1=xtm1(:);
            stab(k-1) = - nanmean(abs(xt - xtm1));
        end
        stab1 = zscore(stab(1:end));
        [out,st,stp] = wave_stability_detect(stab1,0,3);
        hold_wave_len_tmp(j) = sum(out);
    end
    boot(iter) = sum(hold_wave_len_tmp);
end
max(1/length(boot),(sum(stat<=boot))/length(boot))


figure;
hist(boot*20/1e3)
h=vline(stat*20/1e3);
h.LineWidth = 1;
plot_beautify
xlabel('Total wave duration')
ylabel('Hist')
xlim([10 40])

EC176_hold_waves_stats.freq = wave_f;
EC176_hold_waves_stats.dur = wave_dur;
EC176_hold_waves_stats.dcyc = dcyc_hold;
save EC176_hold_waves_stats EC176_hold_waves_stats -v7.3

res_EC176_Mu_hG_plv_waves = res;
res_EC176_mu_pow_waves = mu_pow_waves;
res_EC176_mu_pow_non_waves = mu_pow_non_waves;
save EC176_PAC_MuPower_Waves_HoldPeriod res_EC176_Mu_hG_plv_waves ...
    res_EC176_mu_pow_waves res_EC176_mu_pow_non_waves -v7.3


%%%%%%%%

% phase amplitude coupling between the hG and mu at specific task phases
%bpfilt is the one for mu
hGFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',70,'HalfPowerFrequency2',150, ...
    'SampleRate',Fs);

% mu 
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',14.5,'HalfPowerFrequency2',17.5, ...
    'SampleRate',Fs);

% Example: Low-pass FIR filter for LFO
% bpFilt = designfilt('lowpassiir', 'FilterOrder', 4, ...
%                'HalfPowerFrequency', 3, 'SampleRate', Fs);



mu = filtfilt(bpFilt,zscore(lfp));
mu = angle(hilbert(mu));

hg = filtfilt(hGFilt,zscore(lfp));
hg = abs(hilbert(hg));
hg_mu = filtfilt(bpFilt,hg);
hg_mu = angle(hilbert(hg_mu));

plv_hold=[];
plv_move=[];
for i=1:length(trial_timings)

    % hold period
    st = trial_timings(i).movement.cue(2).time; %anin
    stp = trial_timings(i).movement.cue(3).time; %anin   
    %st = st+0.5;
    %stp=st+3;
    index = (lfp_time >= st) .* (lfp_time<=stp);
    
    hg1 = hg_mu(logical(index),:);
    % hg1 = hg(logical(index),:);
    % hg1=zscore(hg1);
    % hg_mu = filtfilt(bpFilt,hg1);    
    % hg_mu = angle(hilbert(hg_mu));
    
    mu1 = mu(logical(index),:);
    % mu1=zscore(mu1);
    % mu1=angle(hilbert(mu1));
    
    tmp = circ_mean(mu1-hg1);
    plv_hold(i,:) = tmp;

    % move period
    st = trial_timings(i).movement.cue(3).time; %anin
    stp = st+3;    
    index = (lfp_time >= st) .* (lfp_time<=stp);
    
    hg1 = hg_mu(logical(index),:);
    % hg1 = hg(logical(index),:);
    % hg1=zscore(hg1);
    % hg_mu = filtfilt(bpFilt,hg1);
    % hg_mu = angle(hilbert(hg_mu));
    % 
    mu1 = mu(logical(index),:);
    % mu1=zscore(mu1);
    % mu1=angle(hilbert(mu1));
    % 
    tmp = circ_mean(mu1-hg1);
    plv_move(i,:) = tmp;
end

a = exp(1i*plv_hold);
a = mean(a,1);
a = abs(a);

b = exp(1i*plv_move);
b = mean(b,1);
b = abs(b);



% null hypothesis testing for each channel to see if phases are distributed
% uniformly around zero (means no PAC)
pval_hold=[];pval_move=[];
for i=1:size(plv_hold,2)
    if bad_chI(i)==0
        pval_hold(i)=NaN;
        pval_move(i)=NaN;
    else
        ang = plv_hold(:,i);
        [p,z]=circ_rtest(ang); 
        pval_hold(i) = p;

        ang = plv_move(:,i);
        [p,z]=circ_rtest(ang); 
        pval_move(i) = p;
    end
end
[pfdrh,pval] =fdr(pval_hold(~isnan(pval_hold)),0.05);
sum(pval_hold<=pfdrh)
sig_ch_hold = (pval_hold<=pfdrh);
[pfdrm,pval] =fdr(pval_move(~isnan(pval_move)),0.05);
sum(pval_move<=pfdrm)
sig_ch_move = (pval_move<=pfdrm);
% 
% cd('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves')
% save EC176_sig_ch_mu_hG_PAC plv_move plv_hold ...
%     pval_hold pval_move sig_ch_hold sig_ch_move bad_chI -v7.3

% plot on brain 
% hold
figure;
val=a;
good_ch = find(bad_chI==1);
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;
    c='b'; 
    if ms>0.0 && bad_chI(j)==1 && sig_ch_hold(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify
% move
figure;
val=b;
good_ch = find(bad_chI==1);
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix([good_ch],:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*8;
    c='b'; 
    if ms>0.0 && bad_chI(j)==1 && sig_ch_move(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify


figure;
boxplot([a(bad_chI)' b(bad_chI)'],'Notch','off')
xticks(1:2)
xticklabels({'Hold','Move'})
[p,h]=signrank(a(bad_chI),b(bad_chI))
title('EC 176')
ylabel('LFO hG PAC')
plot_beautify
yticks([0:.1:.9])

figure;
hold on
for j=1:length(a)
    if bad_chI(j)
        idx  =[1 2] + 0.1*randn(1,2);
        plot([idx(1),idx(2)],[a(j),b(j)],'Color',[.5 .5 .5 .5])
    end
end
boxplot([a(bad_chI)' b(bad_chI)'])

% plot on brain
val=a-b;
figure;
c_h = ctmr_gauss_plot(cortex,[0 0 0],0,'lh',1,1,1);
e_h = el_add(elecmatrix(good_ch,:), 'color', 'w', 'msize',2);
for j=1:length(val)
    ms = val(j)*10;
    c='b';
    if val(j)>0.0 && bad_chI(j)==1
        e_h = el_add(elecmatrix(j,:), 'color', c,'msize',abs(ms));
    end
end
plot_beautify
title('EC 179 LFO hG PAC (hold)')
sum( (b(bad_chI) - a(bad_chI) > 0 ))/sum(bad_chI)



%%%% plotting the preferred phase angle relationships in PAC %%%%
a = exp(1i*plv_hold);
a = a(:,sig_ch_hold);
a = mean(a,1);
a = angle(a);
figure;rose(a,25)
plot_beautify
title('Prefrred PAC angle between Mu and hG')

% preferred angles at each electrode
a = exp(1i*plv_hold(:,sig_ch_hold));
a = mean(a,1);
a = angle(a);
pax = plot_phases(a);




%%