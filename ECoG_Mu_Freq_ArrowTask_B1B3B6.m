%%  GETTING MU FREQUENCY PER DAY FROM THE OSCILLATION CLUSTERS

%% B3 arrow
clear
clc
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
cd(root_path)
load session_data_B3
load('ECOG_Grid_8596_000067_B3.mat')
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
parallel_check
bad_ch=[108 113 118];
len_days = min(11,length(session_data));
oscill_freq=[];
for days=1:len_days

    disp(['Processing day ' num2str(days)])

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

    folders = session_data(days).folders(online_idx);
    day_date = session_data(days).Day;
    files=[];
    for ii=1:length(folders)
        %folderpath = fullfile(root_path, day_date,'HandOnline',folders{ii},'BCI_Fixed');
        folderpath = fullfile(root_path, day_date,'Robot3DArrow',folders{ii},'BCI_Fixed');
        %cd(folderpath)
        files = [files;findfiles('mat',folderpath)'];
    end

    len = min(100,length(files));
    idx=randperm(length(files),len);
    files= files(idx);
    
    % detecting 1/f stats
    osc_clus=[];
    stats=[];
    pow_freq=[];
    ffreq=[];
    for ii=1:length(files)
        %disp(ii/length(files)*100)
        loaded=true;
        try
            load(files{ii})
        catch
            loaded=false;
        end
        hand=true;
        if loaded && hand
            data_trial = (TrialData.BroadbandData');

            % run power spectrum and 1/f stats on a single trial basis
            task_state = TrialData.TaskState;

            % kinax = [find(task_state==1) find(task_state==2)];
            % kinax=kinax(1:7);

            kinax = [find(task_state==3)];

            data = cell2mat(data_trial(kinax));

            %data=data(:,elec_list);
            spectral_peaks=[];
            stats_tmp=[];
            parfor i=1:size(data,2)
                x = data(:,i);
                if length(x)>=1024
                    [Pxx,F] = pwelch(x,1024,512,1024,1e3);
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
                    % get peaks in power spectrum at specific frequencies
                    power_spect = zscore(power_spect - yhat);
                    [aa ,bb]=findpeaks(power_spect);
                    peak_loc = bb(find(power_spect(bb)>1));
                    freqs = 2.^F1(peak_loc);
                    pow = power_spect(peak_loc);
                    %store
                    spectral_peaks(i).freqs = freqs;
                    spectral_peaks(i).pow = pow;
                end
            end

            % getting oscillation clusters
            if ~isempty(spectral_peaks)
                osc_clus_tmp=[];
                for f=2:40
                    ff = [f-1 f+1];
                    tmp=0;ch_tmp=[];
                    for j=1:length(spectral_peaks)
                        if sum(j==bad_ch)==0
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
        end
    end


    % plot oscillation clusters
    % f=2:40;
    % figure;
    % hold on
    % plot(f,osc_clus/253,'Color',[.5 .5 .5 .5],'LineWidth',.5)
    % plot(f,mean(osc_clus,1)/253,'b','LineWidth',2)
    % xlabel('Frequency')
    % ylabel('Prop. of channels')
    % plot_beautify
    % title('B3 Hand BCI')
    % xlim([2 24])
    % xticks([0:4:24])
    % yticks([0:.2:1])
    f=2:40;
    tmp=mean(osc_clus,1)/253;
    [aa bb]=max(tmp);
    oscill_freq(days) = f(bb);
end
figure;boxplot(oscill_freq)
ylim([5 10])

idx=ones(size(oscill_freq)) + randn(size(oscill_freq))*0.1;
%figure;scatter(idx,oscill_freq,150,'filled','MarkerFaceColor','k')
figure;scatter(idx,oscill_freq,250,'filled')
plot_beautify
ylim([5 10])
xlim([.75 1.25])
xticks ''
yticks(5:10)
ylabel('Dominant Oscillatory Freq. (Hz)')

save oscill_freq_B3_Arrow oscill_freq -v7.3

%% B1 or B6 arrow 

clc;clear

subj ='B6';
if strcmp(subj,'B1')
    root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/';
    cd(root_path)
    %load session_data_B3_Hand
    load('ECOG_Grid_8596_000067_B3.mat')

    folders={'20240515', '20240517', '20240614', ...
        '20240619', '20240621', '20240626',...
        '20240710','20240712'};

elseif strcmp(subj,'B6')
    root_path='/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6';
    cd(root_path)
    %load session_data_B3_Hand
    load('ECOG_Grid_8596_000067_B3.mat')
    addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
    folders = {'20250530','20250610','20250624','20250703','20250708','20250717',...
        '20250917','20250924','20251203','20251204','20251210'};
end
oscill_freq=[];
bad_ch=[108 113 118];
parallel_check
for days=1:length(folders) %if B1-> it is -1

    disp(['Processing day ' num2str(days)])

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
    l = round(length(online_idx)/2);
    online_idx = online_idx(l:end);
    
    
    %%%%%% get online data files %%%%%
    files=[];
    for ii=1:length(online_idx)
        imag_folderpath = fullfile(folderpath, D(online_idx(ii)).name,'BCI_Fixed');
        files = [files;findfiles('mat',imag_folderpath)'];
    end

    len = min(100,length(files));
    idx=randperm(length(files),len);
    files= files(idx);

    osc_clus = get_osc_clus(files,bad_ch);

    f=2:40;
    tmp=mean(osc_clus,1)/253;
    f = f(1:29);
    tmp=tmp(1:29);
    [aa bb]=max(tmp);
    oscill_freq(days) = f(bb);
end

figure;boxplot(oscill_freq)
ylim([0 15])

idx=ones(size(oscill_freq)) + randn(size(oscill_freq))*0.1;
%figure;scatter(idx,oscill_freq,150,'filled','MarkerFaceColor','k')
figure;scatter(idx,oscill_freq,250,'filled')
plot_beautify
ylim([0 15])
xlim([.75 1.25])
xticks ''
ylabel('Dominant Oscillatory Freq. (Hz)')

save oscill_freq_B6_Arrow oscill_freq -v7.3


%% PLOTTING ALL TOGETHER

clc;clear
if ispc
    cd('C:\Users\nikic\Documents\GitHub\ECoG_BCI_TravelingWaves')
    addpath(genpath(pwd))
    addpath 'C:\Users\nikic\Documents\MATLAB'
end

b1 = load('oscill_freq_B1_Arrow.mat');b1=b1.oscill_freq;
b3 = load('oscill_freq_B3_Arrow.mat');b3=b3.oscill_freq;
b6 = load('oscill_freq_B6_Arrow.mat');b6=b6.oscill_freq;

% as scatter plot
res=[b1 b3 b6];
m11 = b1;
m22 = b3;
m33 = b6;
x=1:3;
y=[mean(m11) mean(m22) mean(m33)];
% scatter B1 and B3 and B6 individually
figure; hold on
h=hline(mean(res),'k');
h.LineWidth=3;
h.XData = [0.75 1.25];

x=(1:1) + 0.15*randn(length(m11),1);
h=scatter(x,[m11],70,'filled');
for i=1:1
    h(i).MarkerFaceColor = 'b';
    h(i).MarkerFaceAlpha = 0.3;
end

x=(1:1) + 0.15*randn(length(m22),1);
h=scatter(x,[m22],70,'filled');
for i=1:1
    h(i).MarkerFaceColor = 'r';
    h(i).MarkerFaceAlpha = 0.3;
end


x=(1:1) + 0.15*randn(length(m33),1);
h=scatter(x,[m33],70,'filled');
for i=1:1
    h(i).MarkerFaceColor = 'k';
    h(i).MarkerFaceAlpha = 0.3;
end

ylim([7 11])
yticks([0:1:12])
xlim([.5 1.5])
xticks ''
plot_beautify
ylabel('Frequency (Hz)')


%% PLOTTING SVG


cd('C:\Users\nikic\Documents\Ganguly lab\ECoG BCI\BCI_Paper_Waves_Hand\Paper_text\Figures_New_v3\FigureS7')

set(gcf,'PaperPositionMode','auto');
print(gcf,'Mu_Freq_Arrow_B1B3B6.svg','-dsvg','-painters','-r300');
    