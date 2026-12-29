%% LOOKING AT HOW REPRESENTATIONAL GEOMETRY OF HG CHANGES DURING
%  WAVE EPOCHS COMPARED TO NON WAVE EPOCHS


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

%% WAVE PROCESSING SUBJECTS' DATA



%% load subjects' data
clear;
clc
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))
subj ='B6';
%parpool('threads')

if strcmp(subj,'B1')
    root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/';
    cd(root_path)
    load('ECOG_Grid_8596_000067_B3.mat')
    %load B1_waves_stability_hG
    %load B1_waves_stability_hG_plv
    %load B1_waves_stability_hgFilterBank_PLV_AccStatsCL
    load B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2
    num_targets=7;

elseif strcmp(subj,'B3')    
    root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
    cd(root_path)
    %load session_data_B3_Hand
    load session_data_B3
    load('ECOG_Grid_8596_000067_B3.mat')
    addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
    %load B3_waves_hand_stability_Muller_hG
    %load B3_waves_hand_stability_Muller_hG_plv
    %load B3_waves_stability_hgFilterBank_PLV_AccStatsCL
    %load B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL
    
    load B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2
    num_targets=7;

    %load B3_waves_Hand_stability_hgFilterBank_PLV_AccStatsCL_v2_PLVDelta_New
    %num_targets=12;



elseif strcmp(subj,'B6')
    num_targets=7;
    root_path='/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6';
    cd(root_path)
    %load session_data_B3_Hand
    load('ECOG_Grid_8596_000067_B3.mat')
    addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))
    %load('B6_waves_stability_Muller_hG')
    %load B6_waves_stability_hg_PLV
    %load B6_waves_stability_hgFilterBank_PLV_AccStatsCL
    load B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData
    num_targets=7;
end

%% PRELIMS
% getting CL performance in each subject 

% b6
root_path='/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6';
cd(root_path)
load('B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData','stats_cl_days')
acc_b6=[];
for i=1:length(stats_cl_days)-1
    tmp = stats_cl_days{i};
    acc = [tmp.accuracy];
    l=length(acc);
    l  = round(l/2);
    acc_b6(i) = mean(acc(l:end));
end

% b3
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
cd(root_path)
load('B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2','stats_cl_days')
acc_b3=[];
for i=1:length(stats_cl_days)
    tmp = stats_cl_days{i};
    acc = [tmp.accuracy];
    l=length(acc);
    l  = round(l/2);
    acc_b3(i) = mean(acc(l:end));
end

% b1
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/';
cd(root_path)
load('B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2','stats_cl_days')
acc_b1=[];
for i=1:length(stats_cl_days)
    tmp = stats_cl_days{i};
    acc = [tmp.accuracy];
    l=length(acc);
    l  = round(l/2);
    acc_b1(i) = mean(acc(l:end));
end

% plot as scatter plot
res=100*[acc_b1';acc_b3';acc_b6'];

figure;
hold on
r =100*acc_b1';
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'b','LineWidth',1)
r=100*acc_b3';
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'r','LineWidth',1)
r=100*acc_b6';
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'k','LineWidth',1)
ylabel('CL decoding accuuracy')

boxplot(res)
ylim([0 100])
xticks ''
plot_beautify
xlim([0.8 1.2])
hline(100/7,'--r')

figure;
boxplot(res)


%% ANALYSIS -3 (also channels with greatest wave stability)
% getting the wave data over to RM

% have to get it from the vector field in stats_cl
wave_data={};idx=1;
for days=1:length(stats_cl_hg_days)
    stats_cl_hg = stats_cl_hg_days{days};
    stats_cl = stats_cl_days{days};
    stab_val_total=[];
    for i=1:length(stats_cl_hg)

        stab = stats_cl(i).stab;
        stab1 = zscore(stab(15:end));
        [out,st,stp] = wave_stability_detect(stab1);
        st = st+14;
        stp = stp+14;
        vec_field = stats_cl(i).vec_field;
        wave_maps={};
        
        for j=1:length(out)
             tmp = vec_field(st(j):stp(j),:,:);
             wave_maps{j} = squeeze(mean(tmp,1));

             planar_val_time=tmp;
             stab_val=[];
             for k=2:size(planar_val_time,1)
                 xt = planar_val_time(k,:,:);xt=squeeze(xt);
                 xtm1 = planar_val_time(k-1,:,:);xtm1=squeeze(xtm1);
                 stab_val(k-1,:,:) =  (abs(xt - xtm1));
             end
             stab_val_total = cat(3,stab_val_total,squeeze(mean(stab_val,1)));
        end
        
        wave_data(idx).targetID =  stats_cl(i).target_id;
        wave_data(idx).accuracy =  stats_cl(i).accuracy;
        wave_data(idx).wave_maps = wave_maps;
        wave_data(idx).Day = days;
        wave_data(idx).Context = 'CL';
        idx=idx+1;
    end

    % find out where 

    stats_ol_hg = stats_ol_hg_days{days};
    stats_ol = stats_ol_days{days};
    for i=1:length(stats_ol_hg)

        stab = stats_ol(i).stab;
        stab1 = zscore(stab(15:end));
        [out,st,stp] = wave_stability_detect(stab1);
        st = st+14;
        stp = stp+14;
        vec_field = stats_ol(i).vec_field;
        wave_maps={};
        for j=1:length(out)
            tmp = vec_field(st(j):stp(j),:,:);
            wave_maps{j} = squeeze(mean(tmp,1));
        end

        wave_data(idx).targetID =  stats_ol(i).target_id;
        wave_data(idx).accuracy =  NaN;
        wave_data(idx).wave_maps = wave_maps;
        wave_data(idx).Day = days;
        wave_data(idx).Context = 'OL';
        idx=idx+1;
    end
end

% imagesc stab_val_total
tmp=squeeze(median(stab_val_total,3));
tmp  = max(tmp(:))-tmp;
figure;imagesc((tmp))
figure;imagesc(rot90(tmp,-1))


wave_data_B3 =wave_data;
save wave_data_B3 wave_data_B3 -v7.3

%% ANALYSIS -2 
%MAHAB Distances
% B3 -> flipud 

% looking at hg differences between two conditions, wave vs. non wave
res=[];
elec=[137	143	148	152
159	160	30	28
134	140	170	174
49	45	41	38
221	62	59	56
205	208	211	214
70	66	194	198];
%elec=1:253;
for days=1:length(stats_cl_hg_days)
    disp(['Processing day ' num2str(days)])
    % stats_cl_hg = stats_cl_hg_days{days};
    % stats_cl = stats_cl_days{days};
    a = stats_cl_hg_days{days};
    l = round(length(a)/2);    
    a = a(l+1:end);
    %a=a(end-24:end);
    
    %a = a(1:l);
    stats_cl_hg=a;
   
    D_wave=[];D_nonwave=[];
    for tid0=1:12
        for tid=tid0+1:12
            act1=[];act2=[];
            act1_nonwave=[];act2_nonwave=[];
            for i=1:length(stats_cl_hg)
                if stats_cl_hg(i).target_id ==tid0 
                    tmp = stats_cl_hg(i).hg_wave;
                    tmp = cell2mat(tmp');
                    % for jj=1:size(tmp,2)
                    %     tmp(:,jj) = smooth(tmp(:,jj),10);
                    % end

                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,elec);

                    %if stats_cl(i).accuracy==0
                        act1 = [act1;tmp];
                    %end

                    tmp = stats_cl_hg(i).hg_nonwave;
                    tmp = cell2mat(tmp');
                    % for jj=1:size(tmp,2)
                    %     tmp(:,jj) = smooth(tmp(:,jj),10);
                    % end
                    
                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,elec);

                    act1_nonwave = [act1_nonwave;tmp];
                end
                if stats_cl_hg(i).target_id ==tid 
                    tmp = stats_cl_hg(i).hg_wave;
                    tmp = cell2mat(tmp');
                    % for jj=1:size(tmp,2)
                    %     tmp(:,jj) = smooth(tmp(:,jj),10);
                    % end

                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,elec);

                    %if stats_cl(i).accuracy==0
                        act2 = [act2;tmp];
                    %end

                    tmp = stats_cl_hg(i).hg_nonwave;
                    tmp = cell2mat(tmp');
                    % for jj=1:size(tmp,2)
                    %     tmp(:,jj) = smooth(tmp(:,jj),10);
                    % end

                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,elec);

                    act2_nonwave = [act2_nonwave;tmp];
                end
            end
            d1 = mahal2(act1,act2,2);
            d2 = mahal2(act1_nonwave,act2_nonwave,2);
            D_wave = [D_wave d1];
            D_nonwave = [D_nonwave d2];
        end
    end
    res(days,:) = [median(D_wave) median(D_nonwave)];
end
figure;boxplot(res)
[p,h] = signrank(res(:,1),res(:,2))
xticks(1:2)
xticklabels({'Wave epochs','Non wave epochs'})
ylabel('Pairwise Mahalanobis dist.')
title(subj)
plot_beautify

figure;plot(res)
legend({'Wave','Non wave'})

figure;plot(res(:,2)-res(:,1),'.','MarkerSize',20)

a = res(1:5,2) - res(1:5,1);
b = res(6:end,2) - res(6:end,1);
figure;
boxplot([a b])
signrank(a,b)

%% ANALYSIS -1.5 
%MAHAB Distances single channel level 
% B3 -> flipud 

% looking at hg differences between two conditions, wave vs. non wave
res=[];
elec=[137	143	148
159	160	30
134	140	170
49	45	41
221	62	59];
%elec=1:253;
for days=1:length(stats_cl_hg_days)
    disp(['Processing day ' num2str(days)])
    % stats_cl_hg = stats_cl_hg_days{days};
    % stats_cl = stats_cl_days{days};
    a = stats_cl_hg_days{days};
    % l = round(length(a)/2);    
    % a = a(l+1:end);
    %a=a(end-24:end);
    
    %a = a(1:l);
    stats_cl_hg=a;
   
    D_wave=[];D_nonwave=[];
    for tid0=1:12
        for tid=tid0+1:12
            act1=[];act2=[];
            act1_nonwave=[];act2_nonwave=[];
            for i=1:length(stats_cl_hg)
                if stats_cl_hg(i).target_id ==tid0 
                    tmp = stats_cl_hg(i).hg_wave;
                    tmp = cell2mat(tmp');

                    for jj=1:size(tmp,2)
                        tmp(:,jj) = smooth(tmp(:,jj),10);
                    end

                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,:);

                    %if stats_cl(i).accuracy==0
                        act1 = [act1;tmp];
                    %end

                    tmp = stats_cl_hg(i).hg_nonwave;
                    tmp = cell2mat(tmp');

                    for jj=1:size(tmp,2)
                        tmp(:,jj) = smooth(tmp(:,jj),10);
                    end
                    
                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,:);

                    act1_nonwave = [act1_nonwave;tmp];
                end
                if stats_cl_hg(i).target_id ==tid 
                    tmp = stats_cl_hg(i).hg_wave;
                    tmp = cell2mat(tmp');

                    for jj=1:size(tmp,2)
                        tmp(:,jj) = smooth(tmp(:,jj),10);
                    end

                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,:);

                    %if stats_cl(i).accuracy==0
                        act2 = [act2;tmp];
                    %end

                    tmp = stats_cl_hg(i).hg_nonwave;
                    tmp = cell2mat(tmp');
                    for jj=1:size(tmp,2)
                        tmp(:,jj) = smooth(tmp(:,jj),10);
                    end

                    %size normalization
                    idx=randperm(size(tmp,1),50);
                    tmp = tmp(idx,:);

                    act2_nonwave = [act2_nonwave;tmp];
                end
            end
            d1 = mahal2_singch(act1,act2);
            d2 = mahal2_singch(act1_nonwave,act2_nonwave);
            D_wave = [D_wave d1'];
            D_nonwave = [D_nonwave d2'];
        end
    end
    %res(days,:) = [median(D_wave) median(D_nonwave)];
    tmp1 = mean(mean(D_nonwave(elec,:),2));
    tmp2 = mean(mean(D_wave(elec,:),2));
    res(days,:) = [tmp1 tmp2];
end
figure;boxplot(res)
[p,h] = signrank(res(:,1),res(:,2))
xticks(1:2)
xticklabels({'Nonwave epochs','Wave epochs'})
ylabel('Pairwise Mahalanobis dist.')
title(subj)
plot_beautify

figure;plot(res)
legend({'Non wave','Wave'})

figure;plot(res(:,1)-res(:,2),'.','MarkerSize',20)
y = res(:,1)-res(:,2);
x = 1:10;
mdl=fitlm(x,y,'RobustOpts','on')
xx = linspace(1,10,100);
yfit= predict(mdl,xx');
hold on
plot(xx,yfit,'k','LineWidth',1)
xlabel('Days')
ylabel('Delta Nonwaves Minus waves in Mahab Dist')
plot_beautify
xlim([.5 10.5])

a = res(1:5,1) - res(1:5,2);
b = res(6:end,1) - res(6:end,2);
figure;
boxplot([a b])
signrank(a,b)


figure;
days=1:10;x=days;
plot(days,res(:,1),'.b','MarkerSize',20)
mdl=fitlm(x,res(:,1),'RobustOpts','on')
xx = linspace(1,10,100);
yfit= predict(mdl,xx');
hold on
plot(xx,yfit,'b','LineWidth',1)

plot(days,res(:,2),'.k','MarkerSize',20)
mdl=fitlm(x,res(:,2),'RobustOpts','on')
xx = linspace(1,10,100);
yfit= predict(mdl,xx');
hold on
plot(xx,yfit,'k','LineWidth',1)
xlim([.5 10.5])


%save results_waves_nonwaves_hG_decodingInfo_B3Hand -v7.3

%% ANALYSIS -1.3
% running above many iterations and storing slope values


slope_wave=[];
slope_nonwave=[];
slope_diff=[];
elec=[137	143	148
    159	160	30
    134	140	170
    49	45	41
    221	62	59];
for iter=1:20

    disp(['Iteration ' num2str(iter)])

    % looking at hg differences between two conditions, wave vs. non wave
    res=[];
    
    %elec=1:253;
    for days=1:length(stats_cl_hg_days)
        disp(['Processing day ' num2str(days)])
        % stats_cl_hg = stats_cl_hg_days{days};
        % stats_cl = stats_cl_days{days};
        a = stats_cl_hg_days{days};
        l = round(length(a)/2);
        a = a(l+1:end);
        %a=a(end-24:end);

        %a = a(1:l);
        stats_cl_hg=a;

        D_wave=[];D_nonwave=[];
        for tid0=1:12
            for tid=tid0+1:12
                act1=[];act2=[];
                act1_nonwave=[];act2_nonwave=[];
                for i=1:length(stats_cl_hg)
                    if stats_cl_hg(i).target_id ==tid0
                        tmp = stats_cl_hg(i).hg_wave;
                        tmp = cell2mat(tmp');

                        for jj=1:size(tmp,2)
                            tmp(:,jj) = smooth(tmp(:,jj),10);
                        end

                        %size normalization
                        idx=randperm(size(tmp,1),50);
                        tmp = tmp(idx,:);

                        %if stats_cl(i).accuracy==0
                        act1 = [act1;tmp];
                        %end

                        tmp = stats_cl_hg(i).hg_nonwave;
                        tmp = cell2mat(tmp');

                        for jj=1:size(tmp,2)
                            tmp(:,jj) = smooth(tmp(:,jj),10);
                        end

                        %size normalization
                        idx=randperm(size(tmp,1),50);
                        tmp = tmp(idx,:);

                        act1_nonwave = [act1_nonwave;tmp];
                    end
                    if stats_cl_hg(i).target_id ==tid
                        tmp = stats_cl_hg(i).hg_wave;
                        tmp = cell2mat(tmp');

                        for jj=1:size(tmp,2)
                            tmp(:,jj) = smooth(tmp(:,jj),10);
                        end

                        %size normalization
                        idx=randperm(size(tmp,1),50);
                        tmp = tmp(idx,:);

                        %if stats_cl(i).accuracy==0
                        act2 = [act2;tmp];
                        %end

                        tmp = stats_cl_hg(i).hg_nonwave;
                        tmp = cell2mat(tmp');
                        for jj=1:size(tmp,2)
                            tmp(:,jj) = smooth(tmp(:,jj),10);
                        end

                        %size normalization
                        idx=randperm(size(tmp,1),50);
                        tmp = tmp(idx,:);

                        act2_nonwave = [act2_nonwave;tmp];
                    end
                end
                d1 = mahal2_singch(act1,act2);
                d2 = mahal2_singch(act1_nonwave,act2_nonwave);
                D_wave = [D_wave d1'];
                D_nonwave = [D_nonwave d2'];
            end
        end
        %res(days,:) = [median(D_wave) median(D_nonwave)];
        tmp1 = mean(mean(D_nonwave(elec,:),2));
        tmp2 = mean(mean(D_wave(elec,:),2));
        res(days,:) = [tmp1 tmp2];
    end    
    
    y = res(:,1)-res(:,2);
    x = 1:10;
    mdl=fitlm(x,y,'RobustOpts','on');
    slope_diff = [slope_diff; ...
        [mdl.Coefficients.Estimate(2) mdl.Coefficients.pValue(2)]];

    y = res(:,1);
    x = 1:10;
    mdl=fitlm(x,y,'RobustOpts','on');
    slope_nonwave= [slope_nonwave; ...
        [mdl.Coefficients.Estimate(2) mdl.Coefficients.pValue(2)]];

    y = res(:,2);
    x = 1:10;
    mdl=fitlm(x,y,'RobustOpts','on');
    slope_wave= [slope_wave; ...
        [mdl.Coefficients.Estimate(2) mdl.Coefficients.pValue(2)]];
    
end


%% ANALYSIS -1  (MAIN)
% PLV between mu and hg

% %loading subjects
clear
imaging_B3_waves;
close all
load('ECOG_Grid_8596_000067_B3.mat')


cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker')
load('B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_hg_days')
[res_days_B1] = get_plv_waves(stats_cl_hg_days,ecog_grid,cortex,elecmatrix);
%[res_days_B1] =  get_plv_waves_singleTrials(stats_cl_hg_days);

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load('B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_hg_days')
[res_days_B3] = get_plv_waves(stats_cl_hg_days,ecog_grid,cortex,elecmatrix);
%res_days_B3 =   get_plv_waves_singleTrials(stats_cl_hg_days);

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6')
load('B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData.mat','stats_cl_hg_days')
[res_days_B6] = get_plv_waves(stats_cl_hg_days(1:end-1),ecog_grid,cortex,elecmatrix);
%res_days_B6 =   get_plv_waves_singleTrials(stats_cl_hg_days(1:end-1));

res_days = [res_days_B1;res_days_B3;res_days_B6];
figure;hold on
%b1
idx = [ones(size(res_days_B1,1),1) 2*ones(size(res_days_B1,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B1(:,1),50,'b','LineWidth',1)
scatter(idx(:,2),res_days_B1(:,2),50,'b',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B1(i,1),res_days_B1(i,2)],...
        'Color',[0 0 1 .25])
end

%b3
%figure;hold on
idx = [ones(size(res_days_B3,1),1) 2*ones(size(res_days_B3,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B3(:,1),50,'r','LineWidth',1)
scatter(idx(:,2),res_days_B3(:,2),50,'r',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B3(i,1),res_days_B3(i,2)],...
        'Color',[1 0 0 .25])
end

%b6
%figure;hold on
idx = [ones(size(res_days_B6,1),1) 2*ones(size(res_days_B6,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B6(:,1),50,'k','LineWidth',1)
scatter(idx(:,2),res_days_B6(:,2),50,'k',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B6(i,1),res_days_B6(i,2)],...
        'Color',[0.25 0.25 0.25 .25])
end
xlim([.5 2.5])

boxplot(res_days)
xticks(1:2)
xticklabels({'Wave epochs','Nonwave epochs'})
ylabel('PAC mu and hG')
plot_beautify
%ylim([25 70])

signrank(res_days(:,1),res_days(:,2))



% scatter plot as percentage change
figure;
hold on
a = (res_days_B1);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'b','LineWidth',1)
a = (res_days_B3);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'r','LineWidth',1)
a = (res_days_B6);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'k','LineWidth',1)
ylabel('Percent Increase in PAC')
a = (res_days);
r = 100*((a(:,1)-a(:,2))./a(:,2));
boxplot(r)
ylim([-10 25])
xticks ''
plot_beautify
xlim([0.8 1.2])
hline(0,'--k')

disp(signrank(r))

%%%% STATS, paired test
% perform a LMM
subj_idx = [ones(size(res_days_B1,1),1);2*ones(size(res_days_B3,1),1);...
    3*ones(size(res_days_B6,1),1)];
%bhat = [bhat_mu bhat_lfo];bhat=bhat(:);
dcyc = res_days(:);
oscillation_type = categorical([zeros(size(res_days,1),1);...
    ones(size(res_days,1),1)]);
subject = categorical([subj_idx;subj_idx]);
data = table(dcyc,oscillation_type,subject);
glm = fitlme(data,'dcyc ~ 1+(oscillation_type) + (1|subject)')

% difference with CI via bootstrap
a = res_days(:,1) - res_days(:,2);
ab = sort(bootstrp(1000,@mean,a));
[ab(25) mean(a) ab(975)]
% pval
stat = glm.Coefficients.tStat(2);
boot=[];
bhat_mu  = res_days(:,1);
bhat_lfo  = res_days(:,2);
parfor i=1:1000

    oscillation_type_rand=[];
    subject_rnd = [];
    pac_rnd=[];
    for ii=1:3
        idx = find(subj_idx==ii);
        mu_tmp = bhat_mu(idx);
        lfo_tmp = bhat_lfo(idx);
        subj_tmp = subj_idx(idx);
        osc_tmp = categorical([zeros(size(mu_tmp));ones(size(lfo_tmp))]);
        osc_tmp = osc_tmp(randperm(numel(osc_tmp)));
        
        subject_rnd = [subject_rnd;[subj_tmp;subj_tmp]];
        pac_rnd = [pac_rnd;[mu_tmp;lfo_tmp]];
        oscillation_type_rand = [oscillation_type_rand;osc_tmp];
    end   
    
    data_rnd = table(pac_rnd,oscillation_type_rand,subject_rnd);
    glm_rnd = fitlme(data_rnd,...
        'pac_rnd ~ 1+(oscillation_type_rand) + (1|subject_rnd)');
    boot(i) = glm_rnd.Coefficients.tStat(2);
end

figure;hist(boot)
vline(stat)
max(1/length(boot),sum(boot>abs(stat))/length(boot))

% WSRT
stats=[];
pval=[];
for ii=1:3
    idx = find(subj_idx==ii);
    a = bhat_mu(idx);
    b = bhat_lfo(idx);
    [p,h,s] = signrank(b,a,'method','approximate');
    stats(ii) = s.zval;
    pval(ii) = p;
end
stats
pval

%%%% STATS ON JUST THE PERCENT CHANGE   
a = (res_days);
percent_change = 100*((a(:,1)-a(:,2))./a(:,2));
subject = [ones(size(res_days_B1,1),1);2*ones(size(res_days_B3,1),1);...
    3*ones(size(res_days_B6,1),1)];
data = table(percent_change,subject);
glm = fitlme(data,'percent_change ~ 1+ (1|subject)');

stat=glm.Coefficients.tStat;
boot=[];
parfor i=1:1000
    percent_tmp=[];
    for j=1:3
        idx = find(subject==j);
        tmp = percent_change(idx);
        if rand(1)>=0.5
            tmp = tmp*-1;
        end
        percent_tmp = [percent_tmp;tmp];
    end
    data_tmp = table(percent_tmp,subject);
    glm_boot = fitlme(data_tmp,'percent_tmp ~ 1+ (1|subject)');
    boot(i) = glm_boot.Coefficients.tStat;
end

figure;hist(boot)
vline(stat)
max(1/length(boot),sum(boot>abs(stat))/length(boot))

 [p,h,s] = signrank(percent_change);
 p
 s

 %% ANALYSES -1A (MAIN) : Mu power during waves vs. nonwaves

clear
imaging_B3_waves;
close all
load('ECOG_Grid_8596_000067_B3.mat')



cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker')
load('B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_hg_days')
[res_days_B1] = get_mu_pow_waves(stats_cl_hg_days,ecog_grid,cortex,elecmatrix);


cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load('B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_hg_days')
[res_days_B3] = get_mu_pow_waves(stats_cl_hg_days,ecog_grid,cortex,elecmatrix);

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6')
load('B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData.mat','stats_cl_hg_days')
[res_days_B6] = get_mu_pow_waves(stats_cl_hg_days(1:end-1),ecog_grid,cortex,elecmatrix);

res_days = [res_days_B1;res_days_B3;res_days_B6];
figure;hold on
%b1
idx = [ones(size(res_days_B1,1),1) 2*ones(size(res_days_B1,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B1(:,1),50,'b','LineWidth',1)
scatter(idx(:,2),res_days_B1(:,2),50,'b',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B1(i,1),res_days_B1(i,2)],...
        'Color',[0 0 1 .25])
end

%b3
%figure;hold on
idx = [ones(size(res_days_B3,1),1) 2*ones(size(res_days_B3,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B3(:,1),50,'r','LineWidth',1)
scatter(idx(:,2),res_days_B3(:,2),50,'r',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B3(i,1),res_days_B3(i,2)],...
        'Color',[1 0 0 .25])
end

%b6
%figure;hold on
idx = [ones(size(res_days_B6,1),1) 2*ones(size(res_days_B6,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B6(:,1),50,'k','LineWidth',1)
scatter(idx(:,2),res_days_B6(:,2),50,'k',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B6(i,1),res_days_B6(i,2)],...
        'Color',[0.25 0.25 0.25 .25])
end
xlim([.5 2.5])

boxplot(res_days)
xticks(1:2)
xticklabels({'Wave epochs','Nonwave epochs'})
ylabel('PAC mu and hG')
plot_beautify
%ylim([25 70])

signrank(res_days(:,1),res_days(:,2))



% scatter plot as percentage change
figure;
hold on
a = (res_days_B1);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'b','LineWidth',1)
a = (res_days_B3);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'r','LineWidth',1)
a = (res_days_B6);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'k','LineWidth',1)
ylabel('Percent Increase in PAC')
a = (res_days);
r = 100*((a(:,1)-a(:,2))./a(:,2));
boxplot(r)
ylim([-10 25])
xticks ''
plot_beautify
xlim([0.8 1.2])
hline(0,'--k')

disp(signrank(r))

%%%% STATS, paired test
% perform a LMM
subj_idx = [ones(size(res_days_B1,1),1);2*ones(size(res_days_B3,1),1);...
    3*ones(size(res_days_B6,1),1)];
%bhat = [bhat_mu bhat_lfo];bhat=bhat(:);
dcyc = res_days(:);
oscillation_type = categorical([zeros(size(res_days,1),1);...
    ones(size(res_days,1),1)]);
subject = categorical([subj_idx;subj_idx]);
data = table(dcyc,oscillation_type,subject);
glm = fitlme(data,'dcyc ~ 1+(oscillation_type) + (1|subject)')

% difference with CI via bootstrap
a = res_days(:,1) - res_days(:,2);
ab = sort(bootstrp(1000,@mean,a));
[ab(25) mean(a) ab(975)]
% pval
stat = glm.Coefficients.tStat(2);
boot=[];
bhat_mu  = res_days(:,1);
bhat_lfo  = res_days(:,2);
parfor i=1:1000

    oscillation_type_rand=[];
    subject_rnd = [];
    pac_rnd=[];
    for ii=1:3
        idx = find(subj_idx==ii);
        mu_tmp = bhat_mu(idx);
        lfo_tmp = bhat_lfo(idx);
        subj_tmp = subj_idx(idx);
        osc_tmp = categorical([zeros(size(mu_tmp));ones(size(lfo_tmp))]);
        osc_tmp = osc_tmp(randperm(numel(osc_tmp)));
        
        subject_rnd = [subject_rnd;[subj_tmp;subj_tmp]];
        pac_rnd = [pac_rnd;[mu_tmp;lfo_tmp]];
        oscillation_type_rand = [oscillation_type_rand;osc_tmp];
    end   
    
    data_rnd = table(pac_rnd,oscillation_type_rand,subject_rnd);
    glm_rnd = fitlme(data_rnd,...
        'pac_rnd ~ 1+(oscillation_type_rand) + (1|subject_rnd)');
    boot(i) = glm_rnd.Coefficients.tStat(2);
end

figure;hist(boot)
vline(stat)
max(1/length(boot),sum(boot>abs(stat))/length(boot))

% WSRT
stats=[];
pval=[];
for ii=1:3
    idx = find(subj_idx==ii);
    a = bhat_mu(idx);
    b = bhat_lfo(idx);
    [p,h,s] = signrank(b,a,'method','approximate');
    stats(ii) = s.zval;
    pval(ii) = p;
end
stats
pval

%%%% STATS ON JUST THE PERCENT CHANGE   
a = (res_days);
percent_change = 100*((a(:,1)-a(:,2))./a(:,2));
subject = [ones(size(res_days_B1,1),1);2*ones(size(res_days_B3,1),1);...
    3*ones(size(res_days_B6,1),1)];
data = table(percent_change,subject);
glm = fitlme(data,'percent_change ~ 1+ (1|subject)');

stat=glm.Coefficients.tStat;
boot=[];
parfor i=1:1000
    percent_tmp=[];
    for j=1:3
        idx = find(subject==j);
        tmp = percent_change(idx);
        if rand(1)>=0.5
            tmp = tmp*-1;
        end
        percent_tmp = [percent_tmp;tmp];
    end
    data_tmp = table(percent_tmp,subject);
    glm_boot = fitlme(data_tmp,'percent_tmp ~ 1+ (1|subject)');
    boot(i) = glm_boot.Coefficients.tStat;
end

figure;hist(boot)
vline(stat)
max(1/length(boot),sum(boot>abs(stat))/length(boot))

 [p,h,s] = signrank(percent_change);
 p
 s



%% ANALYSIS 0 and 1 -> VARIANCE, PCA style (MAIN)
% PRINCIPAL ANGLES 
% DIMENSIONAL COLLAPSE  
% hg decouples of mu during waves as compared to non-waves. does the
% dynamic range of hg increase during wave epochs as opposed to non wave
% epochs? is there greater  total variance? 
% At same time, what does it say about the dimensionality of the manifold
% during wave vs. non wave epochs?
% manifold dimensionality: wave epochs have consistently lower
% dimensionality -> there is dimensional collapse


cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker')
load('B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_hg_days')
[res_days_B1,bad_ch] = get_PCs_VAF_DimCollapse(stats_cl_hg_days,7)

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load('B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_hg_days')
[res_days_B3] = get_PCs_VAF_DimCollapse(stats_cl_hg_days,7)

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6')
load('B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData.mat','stats_cl_hg_days')
[res_days_B6,bad_ch] = get_PCs_VAF_DimCollapse(stats_cl_hg_days(1:end-1),7)


% plotting

%figure;boxplot(res)


res_days = [res_days_B1;res_days_B3;res_days_B6];
figure;hold on
%b1
idx = [ones(size(res_days_B1,1),1) 2*ones(size(res_days_B1,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B1(:,1),50,'b','LineWidth',1)
scatter(idx(:,2),res_days_B1(:,2),50,'b',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B1(i,1),res_days_B1(i,2)],...
        'Color',[0 0 1 .25])
end

%b3
%figure;hold on
idx = [ones(size(res_days_B3,1),1) 2*ones(size(res_days_B3,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B3(:,1),50,'r','LineWidth',1)
scatter(idx(:,2),res_days_B3(:,2),50,'r',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B3(i,1),res_days_B3(i,2)],...
        'Color',[1 0 0 .25])
end

%b6
%figure;hold on
idx = [ones(size(res_days_B6,1),1) 2*ones(size(res_days_B6,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B6(:,1),50,'k','LineWidth',1)
scatter(idx(:,2),res_days_B6(:,2),50,'k',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B6(i,1),res_days_B6(i,2)],...
        'Color',[0.25 0.25 0.25 .25])
end
xlim([.5 2.5])
boxplot(res_days)
xticks(1:2)
xticklabels({'Wave epoch hG','Nonwave epoch hG'})
ylabel('Number of PCs for 80% VAF')
plot_beautify
%ylim([25 70])

signrank(res_days(:,1),res_days(:,2))

% figure;hold on
% stem(cumsum(l0)./sum(l0),'LineWidth',1)
% stem(cumsum(l)./sum(l),'LineWidth',1)
% legend({'Wave epochs','Nonwave epochs'})
% plot_beautify
% ylabel('VAF')
% xlabel('PC Number')
% hline(0.8,'--k')

%% ANALYSIS 2 : VARIANCE CHANNEL STYLE (MAIN)
% hypothesis is that since hg decouples from mu, it has more expressiveness
% do it on a channel by channel basis.
% compute channel's mean activity within wave and nonwave epochs in single
% trials. look at the variability across trials. 

% do it for both OL and CL
cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker')
load('B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2.mat',...
    'stats_cl_hg_days','subj','ecog_grid')
[res_days_B1] = get_Channel_TrialVariance(stats_cl_hg_days,7,ecog_grid);

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load('B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2.mat',...
    'stats_cl_hg_days','subj','ecog_grid')
[res_days_B3] = get_Channel_TrialVariance(stats_cl_hg_days,7,ecog_grid);

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6')
load('B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData.mat',...
    'stats_cl_hg_days','subj','ecog_grid')
[res_days_B6] = get_Channel_TrialVariance(stats_cl_hg_days(1:end-1),7,...
    ecog_grid);




res_days = [res_days_B1;res_days_B3;res_days_B6];
figure;hold on
%b1
idx = [ones(size(res_days_B1,1),1) 2*ones(size(res_days_B1,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B1(:,1),50,'b','LineWidth',1)
scatter(idx(:,2),res_days_B1(:,2),50,'b',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B1(i,1),res_days_B1(i,2)],...
        'Color',[0 0 1 .25])
end

%b3
figure;hold on
idx = [ones(size(res_days_B3,1),1) 2*ones(size(res_days_B3,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B3(:,1),50,'r','LineWidth',1)
scatter(idx(:,2),res_days_B3(:,2),50,'r',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B3(i,1),res_days_B3(i,2)],...
        'Color',[1 0 0 .25])
end

%b6
figure;hold on
idx = [ones(size(res_days_B6,1),1) 2*ones(size(res_days_B6,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B6(:,1),50,'k','LineWidth',1)
scatter(idx(:,2),res_days_B6(:,2),50,'k',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B6(i,1),res_days_B6(i,2)],...
        'Color',[0.25 0.25 0.25 .25])
end
xlim([.5 2.5])

boxplot(res_days)
xticks(1:2)
xticklabels({'Wave epoch hG','Nonwave epoch hG'})
ylabel('Trial to Trial variance in mean')
plot_beautify
%ylim([25 70])

signrank(res_days(:,1),res_days(:,2))



% scatter plot as percentage change
figure;
hold on
a = (res_days_B1);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'b','LineWidth',1)
a = (res_days_B3);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'r','LineWidth',1)
a = (res_days_B6);
r = 100*((a(:,1)-a(:,2))./a(:,2));
idx = ones(size(r))+0.03*randn(size(r));
scatter(idx,r,'k','LineWidth',1)
ylabel('Percent Increase in Variance')
a = (res_days);
r = 100*((a(:,1)-a(:,2))./a(:,2));
boxplot(r)
ylim([-5 15])
xticks ''
plot_beautify
xlim([0.8 1.2])
hline(0,'--k')
% 
% res_days=[];pval=[];
% res_std_days=[];
% for days=1:length(stats_cl_hg_days)
%     stats_cl_hg = stats_cl_hg_days{days};
%     D_wave=[];D_nonwave=[];res=[];
%     D_wave_total=[];D_nonwave_total=[];res_std=[];
%     for i=1:length(stats_cl_hg)
%         if stats_cl_hg(i).target_id <=num_targets
%             tmp = stats_cl_hg(i).hg_wave;
%             tmp = cell2mat(tmp');tmp1=tmp;
%             tmp = mean(tmp,1);
%             if ~isempty(tmp) && sum(~isnan(tmp)) == 253
%                 D_wave = cat(1,D_wave,tmp);
%                 D_wave_total = [D_wave_total;tmp1];
%             end
% 
%             tmp = stats_cl_hg(i).hg_nonwave;
%             tmp = cell2mat(tmp');tmp1=tmp;
%             tmp = mean(tmp,1); % or mean here or var
%             if ~isempty(tmp) && sum(~isnan(tmp)) == 253
%                 D_nonwave = cat(1,D_nonwave,tmp);
%                 D_nonwave_total = [D_nonwave_total;tmp1];
%             end
%         end
%     end
%     %res = ([(var(D_wave,1))' (var(D_nonwave,1))']);
%     res = log([(std(D_wave,1))' (std(D_nonwave,1))']);
%     res_std = [(log(std(D_wave_total,1)))' (log(std(D_nonwave_total,1)))'];
%     % figure;
%     % boxplot(res)
%     [p,h] = signrank(res(:,1),res(:,2));
%     pval(days) = ((p<0.05) * (median(res(:,1)) - median(res(:,2))));
%     % xticks(1:2)
%     % xticklabels({'Wave epochs','Non wave epochs'})
%     % ylabel('Variability in mean activity across conditions')
%     res_days =[res_days ;mean(res,1)];
%     res_std_days=[res_std_days;median(res_std,1)];
%     %res_days(days,:,:) = res;
% end
% [p,h] = signrank(res_days(:,1),res_days(:,2))
% mean(res_days)
% %figure;boxplot(res_days,'Notch','off')
% idx=[0.01*randn(size(res_days,1),1) + ones(size(res_days,1),1)...
%     0.01*randn(size(res_days,1),1) + 2*ones(size(res_days,1),1)];
% figure;scatter(idx,res_days)
% xlim([0.5 2.5])
% hold on
% for i=1:size(res_days,1)
%     plot([idx(i,1) idx(i,2)],[res_days(i,1) res_days(i,2)],'Color',[.5 .5 .5 .5]);
% end
% res_days_cl=res_days;
% xticks(1:2)
% xticklabels({'Wave','Non wave'})
% ylabel('Trial to Trial Variance')
% 
% res_std_days_cl=res_std_days;
% 
% res_days=[];pval=[];
% res_std_days=[];
% parfor days=1:length(stats_cl_hg_days)
%     stats_cl_hg = stats_ol_hg_days{days};
%     D_wave=[];D_nonwave=[];res=[];
%     D_wave_total=[];D_nonwave_total=[];res_std=[];
%     for i=1:length(stats_cl_hg)
%         if stats_cl_hg(i).target_id <=7
%             tmp = stats_cl_hg(i).hg_wave;
%             tmp = cell2mat(tmp');tmp1=tmp;
%             tmp = mean(tmp,1);
%             if ~isempty(tmp) && sum(~isnan(tmp)) == 253
%                 D_wave = cat(1,D_wave,tmp);
%                 D_wave_total = [D_wave_total;tmp1];
%             end
% 
%             tmp = stats_cl_hg(i).hg_nonwave;
%             tmp = cell2mat(tmp');tmp1=tmp;
%             tmp = mean(tmp,1); % or mean, var here
%             if ~isempty(tmp) && sum(~isnan(tmp)) == 253
%                 D_nonwave = cat(1,D_nonwave,tmp);
%                 D_nonwave_total = [D_nonwave_total;tmp1];
%             end
%         end
%     end
%     %res = ([(var(D_wave,1))' (var(D_nonwave,1))']);
%     res = log([(std(D_wave,1))' (std(D_nonwave,1))']);
%     res_std = [(log(std(D_wave_total,1)))' (log(std(D_nonwave_total,1)))'];
%     % figure;
%     % boxplot(res)
%     [p,h] = signrank(res(:,1),res(:,2));
%     pval(days) = ((p<0.05) * (median(res(:,1)) - median(res(:,2))))
%     % xticks(1:2)
%     % xticklabels({'Wave epochs','Non wave epochs'})
%     % ylabel('Variability in mean activity across conditions')
%     res_days =[res_days ;mean(res,1)];
%     res_std_days=[res_std_days;median(res_std,1)];
%     %res_days(days,:,:) = res;
% end
% [p,h] = signrank(res_days(:,1),res_days(:,2))
% mean(res_days)
% %figure;boxplot(res_days)
% res_days_ol=res_days;
% res_std_days_ol=res_std_days;
% 
% res=[res_days_ol res_days_cl];
% figure;boxplot(res)
% xticks(1:4)
% xticklabels({'OL wave epochs ','OL nonwave epochs','CL wave epochs',...
%     'CL nonwave epochs'})
% ylabel('Grid-wise across trial variance in mean hG (log)')
% plot_beautify
% title(subj)
% 
% 
% res=[res_std_days_ol res_std_days_cl];
% figure;boxplot(res)
% xticks(1:4)
% xticklabels({'OL wave epochs ','OL nonwave epochs','CL wave epochs',...
%     'CL nonwave epochs'})
% ylabel('Grid-wise variance (log)')
% plot_beautify
% title(subj)
% signrank([res(:,1);res(:,2)],[res(:,3);res(:,4)])

%% ANALYSIS 3
% EXAMINING Representational geometry

res=[];res_var=[];res_ang=[];
parfor days=1:length(stats_cl_hg_days)
    stats_cl_hg = stats_cl_hg_days{days};
    D_wave=[];D_nonwave=[];
    var_wave=[];
    var_nonwave=[];
    ang_wave=[];
    ang_nonwave=[];
    for tid0=1:num_targets
        for tid=tid0+1:num_targets
            act1=[];act2=[];
            act1_nonwave=[];act2_nonwave=[];
            for i=1:length(stats_cl_hg)
                if stats_cl_hg(i).target_id ==tid0
                    tmp = stats_cl_hg(i).hg_wave;
                    tmp = cell2mat(tmp');
                    act1 = [act1;tmp];

                    tmp = stats_cl_hg(i).hg_nonwave;
                    tmp = cell2mat(tmp');
                    act1_nonwave = [act1_nonwave;tmp];
                end
                if stats_cl_hg(i).target_id ==tid
                    tmp = stats_cl_hg(i).hg_wave;
                    tmp = cell2mat(tmp');
                    act2 = [act2;tmp];

                    tmp = stats_cl_hg(i).hg_nonwave;
                    tmp = cell2mat(tmp');
                    act2_nonwave = [act2_nonwave;tmp];
                end
            end
            % for i=1:size(act1,1)
            %     act1(i,:)=act1(i,:)./norm(act1(i,:));                
            % end
            % for i=1:size(act2,1)
            %     act2(i,:)=act2(i,:)./norm(act2(i,:));                
            % end
            % for i=1:size(act1_nonwave,1)
            %     act1_nonwave(i,:)=act1_nonwave(i,:)./norm(act1_nonwave(i,:));                
            % end
            % for i=1:size(act2_nonwave,1)
            %     act2_nonwave(i,:)=act2_nonwave(i,:)./norm(act2_nonwave(i,:));                
            % end

            %if size(act1_nonwave,1) > size(act1,1)
            act1_nonwave=act1_nonwave(1:size(act1,1),:);
            %elseif size(act1_nonwave,1) < size(act1,1)
            %    act1=act1(1:size(act1_nonwave,1),:);
            %end

            %if size(act2_nonwave,1) > size(act2,1)
            act2_nonwave=act2_nonwave(1:size(act2,1),:);
            %elseif size(act2_nonwave,1) < size(act2,1)
            %    act2=act2(1:size(act2_nonwave,1),:);
            %end

            m  = mean([act1;act2;act1_nonwave;act2_nonwave]);
            s = std([act1;act2;act1_nonwave;act2_nonwave]);
            act1 = (act1-m)./s;
            act2 = (act2-m)./s;
             
            act1_nonwave = (act1_nonwave-m)./s;
            act2_nonwave = (act2_nonwave-m)./s;

            d1 = mahal2((act1),(act2),2);
            d2 = mahal2((act1_nonwave),(act2_nonwave),2);
            D_wave = [D_wave d1];
            D_nonwave = [D_nonwave d2];

            % rep geometry, projection on axis
            m1 = mean(act1) - mean(act2);
            m2 = mean(act1_nonwave) - mean(act2_nonwave);
            w1 = m1./norm(m1);
            w2 = m2./norm(m2);
            proj1a = act1 * w1';
            proj1b = act2 * w1';
            var_on_axis_wave = var([proj1a; proj1b]);
            proj2a = act1_nonwave * w2';
            proj2b = act2_nonwave * w2';
            var_on_axis_nonwave = var([proj2a; proj2b]);

            var_wave =[var_wave;var_on_axis_wave];
            var_nonwave =[var_nonwave;var_on_axis_nonwave];

            % rep geometry looking at angle between top PCs and
            % task-subspace : this should be larger during waves

            c1a = cov(act1) + 1e-6*eye(size(act1,2));
            c1b = cov(act2) + 1e-6*eye(size(act2,2));
            c1 = 0.5*(c1a+c1b);
            c2a = cov(act1_nonwave) + 1e-6*eye(size(act1_nonwave,2));
            c2b = cov(act2_nonwave) + 1e-6*eye(size(act2_nonwave,2));
            c2 = 0.5*(c2a+c2b);

            [v1,d1]=eig(c1);d1=diag(d1);
            [d1, idx] = sort(d1, 'descend');
            v1=v1(:,idx);
            [v2,d2]=eig(c2);d2=(diag(d2));
            [d2, idx] = sort(d2, 'descend');
            v2=v2(:,idx);
            % sum(d1)
            % sum(d2)
            % sum(log(d1))
            % sum(log(d2))

            %ang_wave=[ang_wave; subspacea(v1(:,1:15),w1')];
            %ang_nonwave=[ang_wave;subspacea(v2(:,1:15),w2')];
            ang_wave=[ang_wave; norm(w1*v1(:,1:50))];
            ang_nonwave=[ang_wave;norm(w2*v2(:,1:50))];
        end
    end
    res(days,:) = [mean(D_wave) mean(D_nonwave)];
    res_var(days,:) = [mean(var_wave) mean(var_nonwave)];
    res_ang(days,:) = [mean(ang_wave) mean(ang_nonwave)];
end


figure;
boxplot((res))
%res=log(res)
[p,h] = signrank(res(:,1),res(:,2))
xticks(1:2)
xticklabels({'Wave epochs','Non wave epochs'})
ylabel('Pairwise Mahalanobis dist.')
title(subj)
plot_beautify


figure;
boxplot(res_var)
[p,h] = signrank(res_var(:,1),res_var(:,2));
[h,p,tb,st]=ttest(res_var(:,1),res_var(:,2));p
xticks(1:2)
xticklabels({'Wave epochs','Non wave epochs'})
ylabel('Task specific variance')
title(subj)
plot_beautify
tmp=(res_var(:,1)-res_var(:,2))./res_var(:,1);
[p,h]=signrank(tmp)
figure;boxplot(tmp)
hline(0)
plot_beautify
title(subj)
ylabel('Task specific variance')

figure;
boxplot(res_ang)
[p,h] = signrank(res_ang(:,1),res_ang(:,2));
[h,p,tb,st]=ttest(res_ang(:,1),res_ang(:,2));p
xticks(1:2)
xticklabels({'Wave epochs','Non wave epochs'})
ylabel('Alignment index')
title(subj)
plot_beautify
tmp=(res_ang(:,1)-res_ang(:,2))./res_ang(:,1);
[p,h]=signrank(tmp)
figure;boxplot(tmp)
hline(0)
title(subj)
plot_beautify
ylabel('Alignment index')

%% ANALYSIS 3   
% continued from above
% using LDA to see classification accuracy between two movements, trial
% level

%stats_cl=stats_cl_days{8};
%stats_cl_hg = stats_cl_hg_days{8};

res=[];
for iter=1:25
    A={};
    B={};
    for i=1:length(stats_cl)
        if stats_cl(i).target_id == 7
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');
            A = cat(1,A,tmp);
        end

        if stats_cl(i).target_id == 6
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');
            B = cat(1,B,tmp);
        end
    end
    % 2 vs. 6 there are 2038 wave, 3016 nonwave


    total_trials = [A;B];
    %total_idx=[zeros(length(A),1);ones(length(B))];
    if length(A)<length(B)
        aa=randperm(length(B),length(A));
        B=B(aa);
    elseif length(A)>length(B)
        aa=randperm(length(A),length(B));
        A=A(aa);
    end

    train_idx = randperm(length(A),round(0.8*(length(A))));
    I = ones(length(A),1);
    I(train_idx)=0;
    test_idx = find(I==1);

    trainA = A(train_idx);
    trainA=cell2mat(trainA);
    lend = 6000-size(trainA,1);
    xx = randi(size(trainA,1),lend,1);
    tmpA = trainA(xx,:);
    tmpA = 0.01*randn(size(tmpA)) + tmpA;
    trainA = [trainA;tmpA];
    idxA = zeros(size(trainA,1),1);

    trainB = B(train_idx);
    trainB=cell2mat(trainB);
    lend = 5000-size(trainB,1);
    xx = randi(size(trainB,1),lend,1);
    tmpB = trainB(xx,:);
    tmpB = 0.01*randn(size(tmpB)) + tmpB;
    trainB = [trainB;tmpB];
    idxB = ones(size(trainB,1),1);

    if size(trainA,1)>size(trainB,1)
        idx = randperm(size(trainA,1),size(trainB,1));
        trainA = trainA(idx,:);
        idxA = idxA(idx,:);
    elseif size(trainA,1)<size(trainB,1)
        idx = randperm(size(trainB,1),size(trainA,1));
        trainB = trainB(idx,:);
        idxB = idxB(idx,:);
    end

    X = [trainA;trainB];
    Y = [idxA;idxB];

    %3016 data points. Have to bring it down to 2038 (1019 per class).
    % ca = randperm(length(idxA),1300);
    % cb = randperm(length(idxB),1300);
    % trainA = trainA(ca,:);
    % trainB = trainB(ca,:);
    % idxA = idxA(cb,:);
    % idxB = idxB(cb,:);
    % X = [trainA;trainB];
    % Y = [idxA;idxB];

    % aa = randperm(size(X,1),2656);
    % X = X(aa,:);
    % Y = Y(aa,:);

    W = LDA(X,Y);

    % Mdl = fitcdiscr(X, Y, ...
    %     'DiscrimType','linear');

    % test on held out samples
    testA = A(test_idx);
    testA=cell2mat(testA);
    idxA = zeros(size(testA,1),1);
    testB = B(test_idx);
    testB=cell2mat(testB);
    idxB = ones(size(testB,1),1);

    Xtest = [testA;testB];
    Ytest = [idxA;idxB];
    len = length(Ytest);

    L = [ones(len,1) Xtest] * W';
    P = exp(L) ./ repmat(sum(exp(L),2),[1 2]);   
    decodes=[];
    for i=1:size(P,1)
        tmp = P(i,:);
        [aa bb]=max(tmp);
        decodes(i) = bb-1;
    end

    % decodes = predict(Mdl,Xtest);
    % acc = mean(decodes==Ytest);


    res(iter) = sum(Ytest==decodes')/length(decodes);
    %res(iter)=calculateBalancedAccuracy(Ytest,decodes');
end

mean(res)

% 
% k=51;
% figure;plot(zscore(stats_cl(k).stab))
% hline(0)
% hold on
% plot((stats_cl(k).output))
% [out,st,stp]=wave_stability_detect(zscore(stats_cl(k).stab))
% vline(st,'g')
% vline(stp,'r')
%% ANALYSIS 3.5
% LDA across all days rather than just within day

% load the data across all days
A={};B={};
for days=1:length(stats_cl_hg_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    for i=1:length(stats_cl)
        if stats_cl(i).target_id == 1
            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');
            A = cat(1,A,tmp);
        end

        if stats_cl(i).target_id == 6
            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');
            B = cat(1,B,tmp);
        end
    end    
end

res=[];
for iter=1:25
    total_trials = [A;B];
    %total_idx=[zeros(length(A),1);ones(length(B))];
    if length(A)<length(B)
        aa=randperm(length(B),length(A));
        B=B(aa);
    elseif length(A)>length(B)
        aa=randperm(length(A),length(B));
        A=A(aa);
    end

    train_idx = randperm(length(A),round(0.8*(length(A))));
    I = ones(length(A),1);
    I(train_idx)=0;
    test_idx = find(I==1);

    trainA = A(train_idx);
    trainA=cell2mat(trainA);
    % lend = 6000-size(trainA,1);
    % xx = randi(size(trainA,1),lend,1);
    % tmpA = trainA(xx,:);
    % tmpA = 0.01*randn(size(tmpA)) + tmpA;
    % trainA = [trainA;tmpA];
    idxA = zeros(size(trainA,1),1);

    xx=zscore(var(trainA,1));
    [aa bb]=find(abs(xx)>3);
    trainA(:,bb) = 0.001*randn(size(trainA,1),length(bb));

    trainB = B(train_idx);
    trainB=cell2mat(trainB);
    % lend = 5000-size(trainB,1);
    % xx = randi(size(trainB,1),lend,1);
    % tmpB = trainB(xx,:);
    % tmpB = 0.01*randn(size(tmpB)) + tmpB;
    % trainB = [trainB;tmpB];
    idxB = ones(size(trainB,1),1);

    xx=zscore(var(trainB,1));
    [aa bb]=find(abs(xx)>3);
    trainB(:,bb) = 0.001*randn(size(trainB,1),length(bb));

    % if size(trainA,1)>size(trainB,1)
    %     idx = randperm(size(trainA,1),size(trainB,1));
    %     trainA = trainA(idx,:);
    %     idxA = idxA(idx,:);
    % elseif size(trainA,1)<size(trainB,1)
    %     idx = randperm(size(trainB,1),size(trainA,1));
    %     trainB = trainB(idx,:);
    %     idxB = idxB(idx,:);
    % end

    X = [trainA;trainB];
    Y = [idxA;idxB];

    %3016 data points. Have to bring it down to 2038 (1019 per class).
    % ca = randperm(length(idxA),1300);
    % cb = randperm(length(idxB),1300);
    % trainA = trainA(ca,:);
    % trainB = trainB(ca,:);
    % idxA = idxA(cb,:);
    % idxB = idxB(cb,:);
    % X = [trainA;trainB];
    % Y = [idxA;idxB];

    % aa = randperm(size(X,1),2656);
    % X = X(aa,:);
    % Y = Y(aa,:);

    W = LDA(X,Y);

    % Mdl = fitcdiscr(X, Y, ...
    %     'DiscrimType','linear');

    % test on held out samples
    testA = A(test_idx);
    testA=cell2mat(testA);
    idxA = zeros(size(testA,1),1);
    testB = B(test_idx);
    testB=cell2mat(testB);
    idxB = ones(size(testB,1),1);

    xx=zscore(var(testA,1));
    [aa bb]=find(abs(xx)>3);
    testA(:,bb) = 0.001*randn(size(testA,1),length(bb));

    xx=zscore(var(testB,1));
    [aa bb]=find(abs(xx)>3);
    testB(:,bb) = 0.001*randn(size(testB,1),length(bb));




    Xtest = [testA;testB];
    Ytest = [idxA;idxB];
    len = length(Ytest);

    L = [ones(len,1) Xtest] * W';
    P = exp(L) ./ repmat(sum(exp(L),2),[1 2]);
    decodes=[];
    for i=1:size(P,1)
        tmp = P(i,:);
        [aa bb]=max(tmp);
        decodes(i) = bb-1;
    end

    % decodes = predict(Mdl,Xtest);
    % acc = mean(decodes==Ytest);


    %res(iter) = sum(Ytest==decodes')/length(decodes);
    res(iter)=calculateBalancedAccuracy(Ytest,decodes');

end
mean(res)


%% ANALYSIS 3.75
% participation ratio of e.values between wave and non wave epochs data,
% condition by condition

res=[];
for condn=1:num_targets
    A={};B={};
    for days=1:length(stats_cl_hg_days)
        stats_cl = stats_cl_days{days};
        stats_cl_hg = stats_cl_hg_days{days};
        for i=1:length(stats_cl)
            if stats_cl(i).target_id == condn
                tmp = stats_cl_hg(i).hg_nonwave;
                tmp = cell2mat(tmp');
                A = cat(1,A,tmp);
            end

            if stats_cl(i).target_id == condn
                tmp = stats_cl_hg(i).hg_wave;
                tmp = cell2mat(tmp');
                B = cat(1,B,tmp);
            end
        end
    end
    A=cell2mat(A);
    B=cell2mat(B);

    xx=zscore(var(A,1));
    [aa bb]=find(abs(xx)>3);
    A(:,bb) = 0.001*randn(size(A,1),length(bb));

    xx=zscore(var(B,1));
    [aa bb]=find(abs(xx)>3);
    B(:,bb) = 0.001*randn(size(B,1),length(bb));

    if size(A,1) > size(B,1)
        idx = randperm(size(A,1),size(B,1));
        A = A(idx,:);
        %A=A(end-size(B,1)+1:end,:);
    elseif size(A,1) < size(B,1)
        idx = randperm(size(B,1),size(A,1));
        B = B(idx,:);
    end

    [c,s,l]=pca(A);
    prA = sum(l)^2/sum(l.^2);

    [c1,s1,l1]=pca(B);
    prB = sum(l1)^2/sum(l1.^2);

    res = [res;[prA prB]];
end

figure;boxplot(res)
xticks(1:2)
xticklabels({'Non Wave','Wave'})
signrank(res(:,1),res(:,2))
mean(res)
plot_beautify
title(subj)
ylabel('PR')

%% ANALYSIS 4 (MAIN MAIN)
% build a classifer across days looking at decoding performance in hg
% during wave vs. non wave epochs

% B3 -> no smoothing
% B1, B6 -> smoothing  -> this is more probably to get rid of bad channels


addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))
addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_TravelingWaves/'))

num_targets=7;

%%% this is not required when looking at influence of wave detection
%%% threshold on decoding acc
% if strcmp(subj,'B6')
%     stats_cl_days = stats_cl_days(1:end-1);
%     stats_cl_hg_days = stats_cl_hg_days(1:end-1);
%     stats_ol_days = stats_ol_days(1:end-1);
%     stats_ol_hg_days = stats_ol_hg_days(1:end-1);
% end


%B6
bad_ch = [ 15    24    78   100   103   107   143   146   155   185   253];

% B1
%bad_ch = [64	69	93	125	134	141	169	175	215	223	227	233	236	243];

% B3
%bad_ch=[];

% wave
% have to get the data into a cell array of condn_data, with target id and
% neural features
condn_data={};k=1;
for days = 1:length(stats_cl_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    % l = round(length(stats_cl)/2);
    % stats_cl = stats_cl(l+1:end);
    % stats_cl_hg = stats_cl_hg(l+1:end);
    for i=1:length(stats_cl_hg)
        tid=stats_cl_hg(i).target_id;
        if tid<=num_targets
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');

            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),10);
            end

          

            % idx = randperm(size(tmp,1),30);
            % tmp = tmp(idx,:);

            %normalize trial length to that of non waves
            tmp1 = stats_cl_hg(i).hg_nonwave;
            tmp1 = cell2mat(tmp1');

            for j=1:size(tmp1,2)
                tmp1(:,j) =smooth(tmp1(:,j),10);
            end


            if size(tmp,1) > size(tmp1,1)
                idx = randperm(size(tmp,1),size(tmp1,1));
                %idx = 1:size(tmp1,1);
                tmp = tmp(idx,:);
            end

          

            % remove bad channels
            tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));


            % store wave stability values
            % stab = stats_cl(i).stab;
            % [out,st,stp] = wave_stability_detect(zscore(stab));
            % wave_stab=[];
            % for j=1:length(st)
            %     wave_stab=[wave_stab;stab(st(k):stp(k))];
            % end
            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end
end

condn_data1={};k=1;
for i=1:length(condn_data)
    if ~isempty(condn_data(i).neural)
        condn_data1(k).neural = condn_data(i).neural;
        condn_data1(k).targetID = condn_data(i).targetID;
        k=k+1;
    end
end
condn_data=condn_data1;

iterations=10;
[acc_wave,train_permutations,acc_bin_wave,bino_pdf,bino_pdf_chance,del_iter_wave,...
   del_mean_wave] =  accuracy_imagined_data(condn_data, iterations);

% [acc_wave,train_permutations,acc_bin_wave,bino_pdf,bino_pdf_chance] = ...
%     accuracy_imagined_data_Hand_B3(condn_data, iterations);
%accuracy_imagined_data_Hand_B3
%accuracy_imagined_data_Hand_B3
%accuracy_imagined_data

% non wave
condn_data={};k=1;
for days = 1:length(stats_cl_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    % l = round(length(stats_cl)/2);
    % stats_cl = stats_cl(l+1:end);
    % stats_cl_hg = stats_cl_hg(l+1:end);
    for i=1:length(stats_cl_hg)
        tid=stats_cl_hg(i).target_id;
        if tid<=num_targets
            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');

            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),10);
            end

            % % 
            % if size(tmp,1)>62
            %     tmp = tmp(1:62,:);
            % end            

            % idx = randperm(size(tmp,1),30);%20 for CL
            % tmp = tmp(idx,:);

            % %normalize trial length to that of non waves
            tmp1 = stats_cl_hg(i).hg_wave;
            tmp1 = cell2mat(tmp1');

            if size(tmp,1) > size(tmp1,1)
                idx = randperm(size(tmp,1),size(tmp1,1));
                %idx = 1:size(tmp1,1);
                tmp = tmp(idx,:);
            end

            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),10);
            end


            % remove bad channels
            tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));




            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end
end


condn_data1={};k=1;
for i=1:length(condn_data)
    if ~isempty(condn_data(i).neural)
        condn_data1(k).neural = condn_data(i).neural;
        condn_data1(k).targetID = condn_data(i).targetID;
        k=k+1;
    end
end
condn_data=condn_data1;

[acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,bino_pdf_chance,del_iter_nonwave,...
    del_mean_nonwave] = accuracy_imagined_data(condn_data, iterations);

% [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,bino_pdf_chance] = ...
%     accuracy_imagined_data_Hand_B3(condn_data, iterations);

% figure;
% boxplot([del_mean_nonwave' del_mean_wave'])
% xticks(1:2)
% xticklabels({'nonwaves','waves'})
% signrank(del_mean_nonwave,del_mean_wave)
% plot_beautify
% ylabel('Normalized difference in votes between 1st and 2nd class')
% 
% a=[];b=[];
% for i=1:length(del_iter_nonwave)
%     tmp = del_iter_nonwave{i};
%     a(i) = mean(tmp);
% 
%     tmp = del_iter_wave{i};
%     b(i) = mean(tmp);
% end
% figure;
% boxplot([a' b'])
% xticks(1:2)
% xticklabels({'nonwaves','waves'})
% signrank(a,b)
% plot_beautify
% ylabel('Normalized difference in votes between 1st and 2nd class')


% % non wave, least global wave patterns
% condn_data={};k=1;
% for days = 1:length(stats_cl_days)
%     stats_cl = stats_cl_days{days};
%     stats_cl_hg = stats_cl_hg_days{days};
%     for i=1:length(stats_cl)
%         tid=stats_cl(i).target_id;
%         if tid<=num_targets
%             tmp = stats_cl_hg(i).hg_nonwave;
%             stab = stats_cl_hg(i).nonwave_stab;
%             stab_val=[];
%             for j=1:length(stab)
%                 stab_val(j) = median(cell2mat(stab(j)));
%             end
%             [aa bb] = sort(stab_val);
%             len = min(3,length(bb));
%             bb = sort(bb(1:len)); 
% 
%             tmp = cell2mat(tmp(bb)');
% 
%             for j=1:size(tmp,2)
%                 tmp(:,j) =smooth(tmp(:,j),10);
%             end
%             % 
%             condn_data(k).neural = tmp';
%             condn_data(k).targetID = tid;
%             k=k+1;
%         end
%     end
% end
% 
% 
% condn_data1={};k=1;
% for i=1:length(condn_data)
%     if ~isempty(condn_data(i).neural)
%         condn_data1(k).neural = condn_data(i).neural;
%         condn_data1(k).targetID = condn_data(i).targetID;
%         k=k+1;
%     end
% end
% condn_data=condn_data1;
% 
% [acc_nonwave_least,train_permutations,acc_bin_nonwave_least,...
%     bino_pdf,bino_pdf_chance] = ...
%     accuracy_imagined_data(condn_data, iterations);


%accuracy_imagined_data
%accuracy_imagined_data_Hand_B3

res=[];
for i=1:size(acc_nonwave,1)
    %tmp0=squeeze((acc_nonwave_least(i,:,:)));
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(100*res)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
%xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
title('Trial Level Acc.')
signrank(res(:,1),res(:,2))
ylim([40 100])

res=[];
for i=1:size(acc_nonwave,1)
    tmp=squeeze((acc_bin_nonwave(i,:,:)));
    tmp1=squeeze((acc_bin_wave(i,:,:)));
    res(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(res)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
signrank(res(:,1),res(:,2))
title('Bin Level Acc.')


save B6_TopWaves_Zthresh_1_hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders acc_nonwave acc_bin_nonwave acc_wave acc_bin_wave -v7.3

%save hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders acc_nonwave acc_bin_nonwave acc_wave acc_bin_wave -v7.3

%hg_wave_nonwave_MLP 
%hg_wave_nonwave_MLP_3DArrow_CL_v2
%hg_wave_nonwave_MLP_3DArrow_CL_v2_AllData
% hg_wave_nonwave_MLP_3DArrow_CL_AllData_v4_AllFolders for B6 
%hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders.mat % for B6 

% v2 -> using smoothed hG in trialdata, all time points (not just during
% correct decodes)

acc_nonwave=squeeze(mean(acc_nonwave,1));
acc_bin_nonwave=squeeze(mean(acc_bin_nonwave,1));


acc_wave=squeeze(mean(acc_wave,1));
acc_bin_wave=squeeze(mean(acc_bin_wave,1));



disp([mean(diag(acc_wave)) mean(diag(acc_bin_wave))])
disp([mean(diag(acc_nonwave)) mean(diag(acc_bin_nonwave))])



%%%%% MATCHING CONTIGUOUS WINDOW BLOCKS %%%%%
% 
% % wave
% % have to get the data into a cell array of condn_data, with target id and
% % neural features
% condn_data={};k=1;
% for days = 1:length(stats_cl_days)
%     stats_cl = stats_cl_days{days};
%     stats_cl_hg = stats_cl_hg_days{days};
%     for i=1:length(stats_cl)
%         tid=stats_cl(i).target_id;
%         if tid<=num_targets
%             tmp = stats_cl_hg(i).hg_wave;
%             tmp = cell2mat(tmp');
% 
%             % for j=1:size(tmp,2)
%             %     tmp(:,j) =smooth(tmp(:,j),10);
%             % end
% 
%             % normalize trial length to that of non waves 
%             tmp1 = stats_cl_hg(i).hg_nonwave;
%             tmp1 = cell2mat(tmp1');
% 
%             % if size(tmp,1) > size(tmp1,1)
%             %     idx = randperm(size(tmp,1),size(tmp1,1));
%             %     %idx = 1:size(tmp1,1);
%             %     tmp = tmp(idx,:);
%             % end
% 
% 
%             % store wave stability values
%             % stab = stats_cl(i).stab;
%             % [out,st,stp] = wave_stability_detect(zscore(stab));
%             % wave_stab=[];
%             % for j=1:length(st)
%             %     wave_stab=[wave_stab;stab(st(k):stp(k))];
%             % end
%             condn_data(k).neural = tmp';
%             condn_data(k).targetID = tid;
%             k=k+1;
%         end
%     end
% end
% 
% condn_data1={};k=1;
% for i=1:length(condn_data)
%     if ~isempty(condn_data(i).neural)
%         condn_data1(k).neural = condn_data(i).neural;
%         condn_data1(k).targetID = condn_data(i).targetID;
%         k=k+1;
%     end
% end
% condn_data=condn_data1;


%% ANALYSIS 4.01 (MAIN MAIN -> SVM version within day B3 Hand)
% build a classifer across days looking at decoding performance in hg
% during wave vs. non wave epochs

% B3 -> no smoothing
% B1, B6 -> smoothing  -> this is more probably to get rid of bad channels


% B3
bad_ch=[];

% wave
% have to get the data into a cell array of condn_data, with target id and
% neural features
condn_data={};k=1;
for days = 1:length(stats_cl_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    %l = round(length(stats_cl)/2);
    %stats_cl = stats_cl(l+1:end);
    %stats_cl_hg = stats_cl_hg(l+1:end);
    stats_cl_hg = stats_cl_hg(end-24:end);
    stats_cl = stats_cl(end-23:end);
    condn_data={};k=1;
    for i=1:length(stats_cl)
        tid=stats_cl(i).target_id;
        if tid<=num_targets
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');

            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),10);
            end

          

            % idx = randperm(size(tmp,1),30);
            % tmp = tmp(idx,:);

            %normalize trial length to that of non waves
            tmp1 = stats_cl_hg(i).hg_nonwave;
            tmp1 = cell2mat(tmp1');

            for j=1:size(tmp1,2)
                tmp1(:,j) =smooth(tmp1(:,j),10);
            end


            if size(tmp,1) > size(tmp1,1)
                idx = randperm(size(tmp,1),size(tmp1,1));
                %idx = 1:size(tmp1,1);
                tmp = tmp(idx,:);
            end

          

            % remove bad channels
            tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));


            % store wave stability values
            % stab = stats_cl(i).stab;
            % [out,st,stp] = wave_stability_detect(zscore(stab));
            % wave_stab=[];
            % for j=1:length(st)
            %     wave_stab=[wave_stab;stab(st(k):stp(k))];
            % end
            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end

    condn_data1={};k=1;
    for i=1:length(condn_data)
        if ~isempty(condn_data(i).neural)
            condn_data1(k).neural = condn_data(i).neural;
            condn_data1(k).targetID = condn_data(i).targetID;
            k=k+1;
        end
    end
    condn_data=condn_data1;

    iterations=10;
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,bino_pdf_chance] = ...
        accuracy_imagined_data_Hand_B3_svm(condn_data, iterations);
end


condn_data1={};k=1;
for i=1:length(condn_data)
    if ~isempty(condn_data(i).neural)
        condn_data1(k).neural = condn_data(i).neural;
        condn_data1(k).targetID = condn_data(i).targetID;
        k=k+1;
    end
end
condn_data=condn_data1;

iterations=10;
[acc_wave,train_permutations,acc_bin_wave,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data_Hand_B3_svm(condn_data, iterations);


%accuracy_imagined_data_Hand_B3
%accuracy_imagined_data_Hand_B3
%accuracy_imagined_data

% non wave
condn_data={};k=1;
for days = 1:length(stats_cl_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    l = round(length(stats_cl)/2);
    stats_cl = stats_cl(l+1:end);
    stats_cl_hg = stats_cl_hg(l+1:end);
    for i=1:length(stats_cl)
        tid=stats_cl(i).target_id;
        if tid<=num_targets
            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');

            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),10);
            end

            % % 
            % if size(tmp,1)>62
            %     tmp = tmp(1:62,:);
            % end            

            % idx = randperm(size(tmp,1),30);%20 for CL
            % tmp = tmp(idx,:);

            % %normalize trial length to that of non waves
            tmp1 = stats_cl_hg(i).hg_wave;
            tmp1 = cell2mat(tmp1');

            if size(tmp,1) > size(tmp1,1)
                idx = randperm(size(tmp,1),size(tmp1,1));
                %idx = 1:size(tmp1,1);
                tmp = tmp(idx,:);
            end

            % for j=1:size(tmp,2)
            %     tmp(:,j) =smooth(tmp(:,j),10);
            % end


            % remove bad channels
            tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));




            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end
end


condn_data1={};k=1;
for i=1:length(condn_data)
    if ~isempty(condn_data(i).neural)
        condn_data1(k).neural = condn_data(i).neural;
        condn_data1(k).targetID = condn_data(i).targetID;
        k=k+1;
    end
end
condn_data=condn_data1;

% [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,bino_pdf_chance,del_iter_nonwave,...
%     del_mean_nonwave] = accuracy_imagined_data(condn_data, iterations);

[acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data_Hand_B3_svm(condn_data, iterations);


res=[];
for i=1:size(acc_nonwave,1)
    %tmp0=squeeze((acc_nonwave_least(i,:,:)));
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(100*res)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
%xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
title('Trial Level Acc.')
signrank(res(:,1),res(:,2))


res=[];
for i=1:size(acc_nonwave,1)
    tmp=squeeze((acc_bin_nonwave(i,:,:)));
    tmp1=squeeze((acc_bin_wave(i,:,:)));
    res(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(res)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
signrank(res(:,1),res(:,2))
title('Bin Level Acc.')

%save hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders acc_nonwave acc_bin_nonwave acc_wave acc_bin_wave -v7.3
%hg_wave_nonwave_MLP 
%hg_wave_nonwave_MLP_3DArrow_CL_v2
%hg_wave_nonwave_MLP_3DArrow_CL_v2_AllData
% hg_wave_nonwave_MLP_3DArrow_CL_AllData_v4_AllFolders for B6 
%hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders.mat % for B6 

% v2 -> using smoothed hG in trialdata, all time points (not just during
% correct decodes)

acc_nonwave=squeeze(mean(acc_nonwave,1));
acc_bin_nonwave=squeeze(mean(acc_bin_nonwave,1));


acc_wave=squeeze(mean(acc_wave,1));
acc_bin_wave=squeeze(mean(acc_bin_wave,1));



disp([mean(diag(acc_wave)) mean(diag(acc_bin_wave))])
disp([mean(diag(acc_nonwave)) mean(diag(acc_bin_nonwave))])



%%%%% MATCHING CONTIGUOUS WINDOW BLOCKS %%%%%
% 
% % wave
% % have to get the data into a cell array of condn_data, with target id and
% % neural features
% condn_data={};k=1;
% for days = 1:length(stats_cl_days)
%     stats_cl = stats_cl_days{days};
%     stats_cl_hg = stats_cl_hg_days{days};
%     for i=1:length(stats_cl)
%         tid=stats_cl(i).target_id;
%         if tid<=num_targets
%             tmp = stats_cl_hg(i).hg_wave;
%             tmp = cell2mat(tmp');
% 
%             % for j=1:size(tmp,2)
%             %     tmp(:,j) =smooth(tmp(:,j),10);
%             % end
% 
%             % normalize trial length to that of non waves 
%             tmp1 = stats_cl_hg(i).hg_nonwave;
%             tmp1 = cell2mat(tmp1');
% 
%             % if size(tmp,1) > size(tmp1,1)
%             %     idx = randperm(size(tmp,1),size(tmp1,1));
%             %     %idx = 1:size(tmp1,1);
%             %     tmp = tmp(idx,:);
%             % end
% 
% 
%             % store wave stability values
%             % stab = stats_cl(i).stab;
%             % [out,st,stp] = wave_stability_detect(zscore(stab));
%             % wave_stab=[];
%             % for j=1:length(st)
%             %     wave_stab=[wave_stab;stab(st(k):stp(k))];
%             % end
%             condn_data(k).neural = tmp';
%             condn_data(k).targetID = tid;
%             k=k+1;
%         end
%     end
% end
% 
% condn_data1={};k=1;
% for i=1:length(condn_data)
%     if ~isempty(condn_data(i).neural)
%         condn_data1(k).neural = condn_data(i).neural;
%         condn_data1(k).targetID = condn_data(i).targetID;
%         k=k+1;
%     end
% end
% condn_data=condn_data1;

%% ANALYSIS 4.1 (MAIN) -> PLOTTING RESULTS OF ABOVE

%b1
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker/';
cd(root_path)
load hg_wave_nonwave_MLP_3DArrow_CL_v2

res=[];res_bin=[];
for i=1:size(acc_nonwave,1)
    %tmp0=squeeze((acc_nonwave_least(i,:,:)));
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];

    tmp=squeeze((acc_bin_nonwave(i,:,:)));
    tmp1=squeeze((acc_bin_wave(i,:,:)));
    res_bin(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(100*res_bin)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
%xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
title('B1')
signrank(res(:,1),res(:,2))
plot_beautify
res_B1=res;
ylabel('Trial level Decoding Accuracy')
res_bin_B1= res_bin;

%b3
clearvars -except res_B3 res_B1 res_bin_B1
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
cd(root_path)
load hg_wave_nonwave_MLP_3DArrow_CL_v2

res=[];res_bin=[];
for i=1:size(acc_nonwave,1)
    %tmp0=squeeze((acc_nonwave_least(i,:,:)));
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];

    tmp=squeeze((acc_bin_nonwave(i,:,:)));
    tmp1=squeeze((acc_bin_wave(i,:,:)));
    res_bin(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(100*res,'Whisker',2)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
%xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
title('B3')
signrank(res(:,1),res(:,2))
plot_beautify
res_B3=res;
ylabel('Trial level Decoding Accuracy')
res_bin_B3= res_bin;

%b6
clearvars -except res_B3 res_B1 res_bin_B3 res_bin_B1
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6';
cd(root_path)
%load hg_wave_nonwave_MLP_3DArrow_CL_AllData_v3_AllFolders
load hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders

res=[];res_bin=[];
for i=1:size(acc_nonwave,1)
    %tmp0=squeeze((acc_nonwave_least(i,:,:)));
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];

    tmp=squeeze((acc_bin_nonwave(i,:,:)));
    tmp1=squeeze((acc_bin_wave(i,:,:)));
    res_bin(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(100*res,'Whisker',2)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
%xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
title('B6')
signrank(res(:,1),res(:,2))
plot_beautify
res_B6=res;
ylabel('Trial level Decoding Accuracy')
res_bin_B6=res_bin;


res_bin =[res_bin_B1;res_bin_B3;res_bin_B6];
%res_bin =[res_bin_B6];
figure;
boxplot(res_bin,'notch','on')
ylim([0.45 0.625])
signrank(res_bin(:,1),res_bin(:,2))

res_bin =[res_bin_B1;res_bin_B3;res_bin_B6];
%res_bin =[res_bin_B6];
figure;
boxplot(res_bin,'notch','on')
ylim([0.45 0.625])
signrank(res_bin(:,1),res_bin(:,2))


%% ANALYSIS 4.11 (MAIN, PLOTTING PGS Z SCORE ON LOSS IN HG DECODING PERFORMANCE)
% plotting the effect pgs on loss in hg decoding performance

% z>0
[z0c z0pc] = get_percent_decrease_waves_hgDecodingAcc;

% z>0.5
[z05c z05pc] = get_percent_decrease_waves_hgDecodingAcc_05;

% z>1
[z1c z1pc] = get_percent_decrease_waves_hgDecodingAcc_1;

figure;
h=hline(0,'--r');
h.LineWidth=1;
boxplot([z0pc(:) z05pc(:) z1pc(:)]*100,'Symbol', '')
xticks(1:3)
xticklabels({'z>0' ,'z>0.5','z>1'})
xlabel('Phase gradient stability metric')
ylabel('% change in hG decoding acc.')
h=hline(0,'--r');
h.LineWidth=1;
plot_beautify
ylim([-60 10])

figure;
data = [z0pc(:) z05pc(:) z1pc(:)]*100;
boxchart(data, 'MarkerStyle', 'none')
xticklabels({'z>0' ,'z>0.5','z>1'})
xlabel('Phase gradient stability metric')
ylabel('% change in hG decoding acc.')
plot_beautify
yline(0, 'r--', 'LineWidth', 1.0)
ylim([-60 10])

% PLOTTING INDIVIDUAL PARTICIPANTS AND REGRESSION LINES AND DOING LME
figure;
hold on
xlim([0.5 3.5])
m = mean(z0pc)*100;
s = std(z0pc)/sqrt(size(z0pc,1))*100;
idx = 1 + randn(3,1)*0.1;
col = {'b','r','k'};%b1,b3,b6
for i=1:length(col)
    plot(idx(i),m(i),'.','Color',col{i},'MarkerSize',20);
    errorbar(idx(i),m(i),s(i),'Color',col{i},'MarkerFaceColor',col{i})
end

m = mean(z05pc)*100;
s = std(z05pc)/sqrt(size(z05pc,1))*100;
idx = 2 + randn(3,1)*0.1;
col = {'b','r','k'};%b1,b3,b6
for i=1:length(col)
    plot(idx(i),m(i),'.','Color',col{i},'MarkerSize',20);
    errorbar(idx(i),m(i),s(i),'Color',col{i},'MarkerFaceColor',col{i})
end

m = mean(z1pc)*100;
s = std(z1pc)/sqrt(size(z1pc,1))*100;
idx = 3 + randn(3,1)*0.1;
col = {'b','r','k'};%b1,b3,b6
for i=1:length(col)
    plot(idx(i),m(i),'.','Color',col{i},'MarkerSize',20);
    errorbar(idx(i),m(i),s(i),'Color',col{i},'MarkerFaceColor',col{i})
end

hline(0,'--r')
xticks(1:3)
xticklabels({'z>0','z>0.5','z>1'})
plot_beautify

%% ANALYSIS 4.12 (CONTROL FOR WAVE VS NON WAVE HG DECODING PERF, MAIN MAIN)
% build a classifer across days looking at decoding performance in hg
% during wave vs. non wave epochs

%%%% IMPORTANT %%%
% B3 -> no smoothing
% B1, B6 -> smoothing  -> this is more probably to get rid of bad channels
%%%% IMPORTANT %%%

addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))

num_targets=7;

if strcmp(subj,'B6')
    stats_cl_days = stats_cl_days(1:end-1);
    stats_cl_hg_days = stats_cl_hg_days(1:end-1);
    stats_ol_days = stats_ol_days(1:end-1);
    stats_ol_hg_days = stats_ol_hg_days(1:end-1);
end


if strcmp(subj,'B6')
    bad_ch = [ 15    24    78   100   103   107   143   146   155   185   253];
elseif strcmp(subj,'B1')
    bad_ch = [64	69	93	125	134	141	169	175	215	223	227	233	236	243];
elseif strcmp(subj,'B3')
    bad_ch=[];
end


%%%% GET THE ACTUAL TEST STATISTIC
stat=[];
iterations=5;
for iter = 1:10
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
    save TrueStatistic_boot_main_Participant_B1 stat -v7.3

end

mean(stat)

%%%% TRUE NULL HYPOTHESIS
% step 1: shuffle labels between waves and nonwaves within a trial and keep
% indices
% step 2: random duration matching, 10 times, and then each time apply
% swapped indices
% step 3: 5 fold CV for waves and nonwaves seperately for each random
% duration matching
% step 4: average the difference between waves and nonwaves decoding
% performance
% step 5: repeat steps 1 and 4 30 times
% step 6: generate gaussian distribution, get approx. p value. 

condn_data_wave_og_main = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
condn_data_nonwave_og_main = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
boot_main=[];
for iter = 2:5
    tic
    % shuffling indices
    labels = rand(length(condn_data_wave_og_main),1);
    labels(labels<=0.5) = 0;
    labels(labels~=0) = 1;
    iterations = 5;
    boot=[];
    for inner_loop = 1:10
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

        % store
        save boot_stats_main_Participant_B1 boot_main boot -v7.3
    end
    boot_main(iter) = mean(boot);
    save boot_stats_main_Participant_B1 boot_main boot -v7.3
    toc   
end


condn_data_wave_og_main = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
condn_data_nonwave_og_main = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);

boot=[];
iterations=5;
for iter=1:30
    disp(['bootstrap iteration  ' num2str(iter)])
    condn_data_wave_og = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);


    condn_data_wave=[];
    condn_data_nonwave=[];
    for i=1:length(condn_data_wave_og)
        if rand(1)>=0.5 % flip labels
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

    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave, iterations);
    acc_wave = squeeze(mean(acc_wave,1));

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave, iterations);
    acc_nonwave = squeeze(mean(acc_nonwave,1));

    boot(iter) = mean(diag(acc_nonwave)) - mean(diag(acc_wave))

    boot_MLP_hG_wave_nonwave_B1_new = boot;
    save boot_MLP_hG_wave_nonwave_B1_new boot_MLP_hG_wave_nonwave_B1_new -v7.3

    % test hypothesis
    % [pval1,pval2] = test_hG_wave_nonwave_dec_acc(boot,subj);
    % fprintf('Pval for abs: %.4f, pval for full: %.4f, at iteration %d \n',...
    %     pval1,pval2,iter);
end


% compare to actual data
clear acc_nonwave acc_wave
if strcmp(subj,'B1')
    load hg_wave_nonwave_MLP_3DArrow_CL_v2
elseif strcmp(subj,'B3')
    load hg_wave_nonwave_MLP_3DArrow_CL_v2
elseif strcmp(subj,'B6')
    %load hg_wave_nonwave_MLP_3DArrow_CL_AllData_v4_AllFolders
    %load hg_wave_nonwave_MLP_3DArrow_CL_AllData_v3_AllFolders
    load hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders    
end

res=[];
for i=1:size(acc_nonwave,1)
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
end
stat = mean(res(:,1)-res(:,2));

boot_val=[];
for i=1:1000
    idx = randi(length(boot),1,size(acc_nonwave,1));
    boot_val(i) = mean(boot(idx));
end
figure;
hist(boot_val)
vline(stat)
1-sum(stat>=(boot_val))/length(boot_val)
% 
% res=[];
% for i=1:size(acc_nonwave,1)
%     %tmp0=squeeze((acc_nonwave_least(i,:,:)));
%     tmp=squeeze((acc_nonwave(i,:,:)));
%     tmp1=squeeze((acc_wave(i,:,:)));
%     %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
%     res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
% end
% figure;boxplot(100*res)
% xticks(1:2)
% xticklabels({'Non wave epochs', 'Wave epochs'})
% %xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
% title('Trial Level Acc.')
% signrank(res(:,1),res(:,2))
% ylim([40 100])
% 
% res=[];
% for i=1:size(acc_nonwave,1)
%     tmp=squeeze((acc_bin_nonwave(i,:,:)));
%     tmp1=squeeze((acc_bin_wave(i,:,:)));
%     res(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
% end
% figure;boxplot(res)
% xticks(1:2)
% xticklabels({'Non wave epochs', 'Wave epochs'})
% signrank(res(:,1),res(:,2))
% title('Bin Level Acc.')

%save hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders acc_nonwave acc_bin_nonwave acc_wave acc_bin_wave -v7.3
%hg_wave_nonwave_MLP 
%hg_wave_nonwave_MLP_3DArrow_CL_v2
%hg_wave_nonwave_MLP_3DArrow_CL_v2_AllData
% hg_wave_nonwave_MLP_3DArrow_CL_AllData_v4_AllFolders for B6 
%hg_wave_nonwave_MLP_3DArrow_CL_AllData_v5_AllFolders.mat % for B6 

% v2 -> using smoothed hG in trialdata, all time points (not just during
% correct decodes)


%%% (IMPT) now running across different subsamples of duration matching
res_overall=[];
iterations=5;
for iter=1:3

    disp(['Processing iter ' num2str(iter)])
    condn_data_wave_og = get_condn_data_wave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    condn_data_nonwave_og = get_condn_data_nonwave(stats_cl_hg_days,stats_cl_days,bad_ch,num_targets);
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,...
        bino_pdf_chance,del_iter_wave,del_mean_wave] = ...
        accuracy_imagined_data(condn_data_wave_og, iterations);
    acc_wave = squeeze(mean(acc_wave,1));
    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,...
        bino_pdf_chance,del_iter_nonwave,del_mean_nonwave] = ...
        accuracy_imagined_data(condn_data_nonwave_og, iterations);
    acc_nonwave = squeeze(mean(acc_nonwave,1));
     res_overall(iter) = 100*(mean(diag(acc_nonwave)) - mean(diag(acc_wave)))


     % res_overall_B1_arrow_repeatedDurationMatch = res_overall;
     % save res_overall_B1_arrow_repeatedDurationMatch res_overall_B1_arrow_repeatedDurationMatch -v7.3

end

%%%% GET THE ACTUAL TEST STATISTIC
stat=[];
iterations=5;
for iter = 1:3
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
    save TrueStatistic_boot_main_Participant_B1 stat -v7.3

end

mean(stat)



%% ANALYSIS 4.5 WITHIN DAY VERSION OF ABOVE
% build a classifer across days looking at decoding performance in hg
% during wave vs. non wave epochs

% have to get the data into a cell array of condn_data, with target id and
% neural features

iterations=10;
num_targets=7;
acc_wave_days=[];
acc_nonwave_days=[];
for days = 1:length(stats_cl_days)
    disp(['Processing Day ' num2str(days)])
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};

    % during wave epochs
    condn_data={};k=1;
    for i=1:length(stats_cl)
        tid=stats_cl(i).target_id;
        if tid<=num_targets+1
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');
            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),15);
            end
            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end

    condn_data1={};k=1;
    for i=1:length(condn_data)
        if ~isempty(condn_data(i).neural)
            condn_data1(k).neural = condn_data(i).neural;
            condn_data1(k).targetID = condn_data(i).targetID;
            k=k+1;
        end
    end
    condn_data=condn_data1;
    
    [acc_wave,train_permutations,acc_bin_wave,bino_pdf,bino_pdf_chance] = ...
        accuracy_imagined_data_8DoF(condn_data, iterations);
    acc_wave = squeeze(nanmean(acc_wave,1));
    acc_wave_days(:,days) = diag(acc_wave);


    % during non wave epochs
    condn_data={};k=1;
    for i=1:length(stats_cl)
        tid=stats_cl(i).target_id;
        if tid<=num_targets+1
            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');
            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),15);
            end
            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end

    condn_data1={};k=1;
    for i=1:length(condn_data)
        if ~isempty(condn_data(i).neural)
            condn_data1(k).neural = condn_data(i).neural;
            condn_data1(k).targetID = condn_data(i).targetID;
            k=k+1;
        end
    end
    condn_data=condn_data1;

    [acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data_8DoF(condn_data, iterations);
    acc_nonwave = squeeze(nanmean(acc_nonwave,1));
    acc_nonwave_days(:,days) = diag(acc_nonwave);

end

figure;plot(median(acc_wave_days))
hold on
plot(median(acc_nonwave_days))
legend('Waves','Nonwaves')

x=[1:10]';
y = [median(acc_nonwave_days)]';
[bhat p wh se ci t_stat]=robust_fit(x,y,2);p


%% ANALYSIS 4.55
% 2nd order linear transformation of data to see if decoding acc. can be
%recovered
% B3 -> no smoothing
% B1, B6 -> smoothing  -> this is more probably to get rid of bad channels

addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))

num_targets=7;

if strcmp(subj,'B6')
    stats_cl_days = stats_cl_days(1:end-1);
    stats_cl_hg_days = stats_cl_hg_days(1:end-1);
    stats_ol_days = stats_ol_days(1:end-1);
    stats_ol_hg_days = stats_ol_hg_days(1:end-1);
end


%B6
%bad_ch = [ 15    24    78   100   103   107   143   146   155   185   253];

% B1
bad_ch = [64	69	93	125	134	141	169	175	215	223	227	233	236	243];


% wave
% have to get the data into a cell array of condn_data, with target id and
% neural features
condn_data={};k=1;
for days = 1:length(stats_cl_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    for i=1:length(stats_cl)
        tid=stats_cl(i).target_id;
        if tid<=num_targets
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');

            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),10);
            end

          

            % idx = randperm(size(tmp,1),30);
            % tmp = tmp(idx,:);

            %normalize trial length to that of non waves
            tmp1 = stats_cl_hg(i).hg_nonwave;
            tmp1 = cell2mat(tmp1');

            if size(tmp,1) > size(tmp1,1)
                idx = randperm(size(tmp,1),size(tmp1,1));
                %idx = 1:size(tmp1,1);
                tmp = tmp(idx,:);
            end

            % for j=1:size(tmp,2)
            %     tmp(:,j) =smooth(tmp(:,j),10);
            % end


            % remove bad channels
            tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));


            % store wave stability values
            % stab = stats_cl(i).stab;
            % [out,st,stp] = wave_stability_detect(zscore(stab));
            % wave_stab=[];
            % for j=1:length(st)
            %     wave_stab=[wave_stab;stab(st(k):stp(k))];
            % end
            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end
end

condn_data1={};k=1;
for i=1:length(condn_data)
    if ~isempty(condn_data(i).neural)
        condn_data1(k).neural = condn_data(i).neural;
        condn_data1(k).targetID = condn_data(i).targetID;
        k=k+1;
    end
end
condn_data=condn_data1;

iterations=10;
[acc_wave,train_permutations,acc_bin_wave,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data(condn_data, iterations);
%accuracy_imagined_data_Hand_B3
%accuracy_imagined_data_Hand_B3

% non wave
condn_data={};k=1;
for days = 1:length(stats_cl_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    for i=1:length(stats_cl)
        tid=stats_cl(i).target_id;
        if tid<=num_targets
            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');

            for j=1:size(tmp,2)
                tmp(:,j) =smooth(tmp(:,j),10);
            end

            % % 
            % if size(tmp,1)>62
            %     tmp = tmp(1:62,:);
            % end            

            % idx = randperm(size(tmp,1),30);%20 for CL
            % tmp = tmp(idx,:);

            % %normalize trial length to that of non waves
            tmp1 = stats_cl_hg(i).hg_wave;
            tmp1 = cell2mat(tmp1');

            if size(tmp,1) > size(tmp1,1)
                idx = randperm(size(tmp,1),size(tmp1,1));
                %idx = 1:size(tmp1,1);
                tmp = tmp(idx,:);
            end

            % for j=1:size(tmp,2)
            %     tmp(:,j) =smooth(tmp(:,j),10);
            % end


             % remove bad channels
            %tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));




            condn_data(k).neural = tmp';
            condn_data(k).targetID = tid;
            k=k+1;
        end
    end
end


condn_data1={};k=1;
for i=1:length(condn_data)
    if ~isempty(condn_data(i).neural)
        condn_data1(k).neural = condn_data(i).neural;
        condn_data1(k).targetID = condn_data(i).targetID;
        k=k+1;
    end
end
condn_data=condn_data1;

[acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data(condn_data, iterations);

% % non wave, least global wave patterns
% condn_data={};k=1;
% for days = 1:length(stats_cl_days)
%     stats_cl = stats_cl_days{days};
%     stats_cl_hg = stats_cl_hg_days{days};
%     for i=1:length(stats_cl)
%         tid=stats_cl(i).target_id;
%         if tid<=num_targets
%             tmp = stats_cl_hg(i).hg_nonwave;
%             stab = stats_cl_hg(i).nonwave_stab;
%             stab_val=[];
%             for j=1:length(stab)
%                 stab_val(j) = median(cell2mat(stab(j)));
%             end
%             [aa bb] = sort(stab_val);
%             len = min(3,length(bb));
%             bb = sort(bb(1:len)); 
% 
%             tmp = cell2mat(tmp(bb)');
% 
%             for j=1:size(tmp,2)
%                 tmp(:,j) =smooth(tmp(:,j),10);
%             end
%             % 
%             condn_data(k).neural = tmp';
%             condn_data(k).targetID = tid;
%             k=k+1;
%         end
%     end
% end
% 
% 
% condn_data1={};k=1;
% for i=1:length(condn_data)
%     if ~isempty(condn_data(i).neural)
%         condn_data1(k).neural = condn_data(i).neural;
%         condn_data1(k).targetID = condn_data(i).targetID;
%         k=k+1;
%     end
% end
% condn_data=condn_data1;
% 
% [acc_nonwave_least,train_permutations,acc_bin_nonwave_least,...
%     bino_pdf,bino_pdf_chance] = ...
%     accuracy_imagined_data(condn_data, iterations);


%accuracy_imagined_data
%accuracy_imagined_data_Hand_B3

res=[];
for i=1:size(acc_nonwave,1)
    %tmp0=squeeze((acc_nonwave_least(i,:,:)));
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(100*res)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
%xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
title('Trial Level Acc.')
signrank(res(:,1),res(:,2))
ylim([40 100])

res=[];
for i=1:size(acc_nonwave,1)
    tmp=squeeze((acc_bin_nonwave(i,:,:)));
    tmp1=squeeze((acc_bin_wave(i,:,:)));
    res(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(res)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
signrank(res(:,1),res(:,2))
title('Bin Level Acc.')

%save hg_wave_nonwave_MLP_3DArrow_CL_AllData_v4_AllFolders acc_nonwave acc_bin_nonwave acc_wave acc_bin_wave -v7.3
%hg_wave_nonwave_MLP 
%hg_wave_nonwave_MLP_3DArrow_CL_v2
%hg_wave_nonwave_MLP_3DArrow_CL_v2_AllData
% hg_wave_nonwave_MLP_3DArrow_CL_AllData_v4_AllFolders for B6 

% v2 -> using smoothed hG in trialdata, all time points (not just during
% correct decodes)

acc_nonwave=squeeze(mean(acc_nonwave,1));
acc_bin_nonwave=squeeze(mean(acc_bin_nonwave,1));


acc_wave=squeeze(mean(acc_wave,1));
acc_bin_wave=squeeze(mean(acc_bin_wave,1));



disp([mean(diag(acc_wave)) mean(diag(acc_bin_wave))])
disp([mean(diag(acc_nonwave)) mean(diag(acc_bin_nonwave))])



%%%%% MATCHING CONTIGUOUS WINDOW BLOCKS %%%%%
% 
% % wave
% % have to get the data into a cell array of condn_data, with target id and
% % neural features
% condn_data={};k=1;
% for days = 1:length(stats_cl_days)
%     stats_cl = stats_cl_days{days};
%     stats_cl_hg = stats_cl_hg_days{days};
%     for i=1:length(stats_cl)
%         tid=stats_cl(i).target_id;
%         if tid<=num_targets
%             tmp = stats_cl_hg(i).hg_wave;
%             tmp = cell2mat(tmp');
% 
%             % for j=1:size(tmp,2)
%             %     tmp(:,j) =smooth(tmp(:,j),10);
%             % end
% 
%             % normalize trial length to that of non waves 
%             tmp1 = stats_cl_hg(i).hg_nonwave;
%             tmp1 = cell2mat(tmp1');
% 
%             % if size(tmp,1) > size(tmp1,1)
%             %     idx = randperm(size(tmp,1),size(tmp1,1));
%             %     %idx = 1:size(tmp1,1);
%             %     tmp = tmp(idx,:);
%             % end
% 
% 
%             % store wave stability values
%             % stab = stats_cl(i).stab;
%             % [out,st,stp] = wave_stability_detect(zscore(stab));
%             % wave_stab=[];
%             % for j=1:length(st)
%             %     wave_stab=[wave_stab;stab(st(k):stp(k))];
%             % end
%             condn_data(k).neural = tmp';
%             condn_data(k).targetID = tid;
%             k=k+1;
%         end
%     end
% end
% 
% condn_data1={};k=1;
% for i=1:length(condn_data)
%     if ~isempty(condn_data(i).neural)
%         condn_data1(k).neural = condn_data(i).neural;
%         condn_data1(k).targetID = condn_data(i).targetID;
%         k=k+1;
%     end
% end
% condn_data=condn_data1;



%% ANALYSIS 4.6 
% COMPARING DECODING ACC AFTER TRANSFORMING WAVE TO NONWAVE

addpath(genpath('/home/user/Documents/Repositories/ECoG_BCI_HighDim/'))
tid = [condn_data.targetID];
% 
% for i=1:7
%     idx = find(tid==i);
%     Xw = [condn_data(idx).wave_neural];
%     Xnw = [condn_data(idx).nonwave_neural];
% 
%     nt_w=[];
%     nt_nw=[];
%     for j=1:length(condn_data)
%         if condn_data(j).targetID==i
%             tmp=condn_data(j).wave_neural;
%             nt_w = [nt_w size(tmp,2)];
% 
%             tmp=condn_data(j).nonwave_neural;
%             nt_nw = [nt_nw size(tmp,2)];
%         end
%     end
% 
%     Xw_aligned = match_1st_2nd_moments(Xw', Xnw', nt_w, nt_nw);
% 
%     start_idx = 1;k=1;
%     for ii = 1:length(condn_data)
% 
%         if  condn_data(ii).targetID==i
% 
%             T = nt_w(k);
%             idx = start_idx:(start_idx+T-1);
% 
%             % Extract this trial
%             trial_data = Xw_aligned(idx,:);    % T × 253
% 
%             % Transpose back to 253 × T
%             condn_data(ii).wave_neural_aligned = trial_data';
% 
%             start_idx = start_idx + T;
%             k=k+1;
%         end
%     end
% end



% get data
condn_data_wave={};
condn_data_nonwave={};
condn_data_nonwave_hat={};
k=1;
for i=1:length(condn_data)
    tmp=condn_data(i).wave_neural';
    tmp1=condn_data(i).nonwave_neural';
    %tmp2 = condn_data(i).wave_neural_aligned';
    targetID = condn_data(i).targetID;

    if size(tmp,1) > size(tmp1,1)
        idx = randperm(size(tmp,1),size(tmp1,1));
        %idx = 1:size(tmp1,1);
        tmp = tmp(idx,:);
        tmp2 = tmp2(idx,:);
    end
    condn_data_wave(i).neural = tmp';
    condn_data_wave(i).targetID = targetID;
    
    %condn_data_nonwave_hat(i).neural = tmp2';
    %condn_data_nonwave_hat(i).targetID = targetID;

    if size(tmp,1) < size(tmp1,1)
        idx = randperm(size(tmp1,1),size(tmp,1));
        %idx = 1:size(tmp1,1);
        tmp1 = tmp1(idx,:);
    end

    condn_data_nonwave(i).neural = tmp1';
    condn_data_nonwave(i).targetID = targetID;
end


condn_data_wave = remove_bad_trials(condn_data_wave);
condn_data_nonwave = remove_bad_trials(condn_data_nonwave);


condn_data_nonwave_hat={};
tid = [condn_data.targetID];
for i=1:7
    idx = find(tid==i);
    Xw = [condn_data_wave(idx).neural];
    Xnw = [condn_data_nonwave(idx).neural];

    nt_w=[];
    nt_nw=[];
    for j=1:length(condn_data)
        if condn_data(j).targetID==i
            tmp=condn_data_wave(j).neural;
            nt_w = [nt_w size(tmp,2)];

            tmp=condn_data_nonwave(j).neural;
            nt_nw = [nt_nw size(tmp,2)];
        end
    end

    Xw_aligned = match_1st_2nd_moments(Xw', Xnw', nt_w, nt_nw);

    start_idx = 1;k=1;xx=[];
    for ii = 1:length(condn_data)

        if  condn_data(ii).targetID==i
            xx=[xx ii];

            T = nt_w(k);
            idx1 = start_idx:(start_idx+T-1);

            % Extract this trial
            trial_data = Xw_aligned(idx1,:);    % T × 253

            % Transpose back to 253 × T
            condn_data_nonwave_hat(ii).neural = trial_data';
            condn_data_nonwave_hat(ii).targetID = i;

            start_idx = start_idx + T;
            k=k+1;
        end
    end
end
condn_data_nonwave_hat = remove_bad_trials(condn_data_nonwave_hat);

iterations=10;
[acc_wave,train_permutations,acc_bin_wave,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data(condn_data_wave, iterations);
[acc_nonwave,train_permutations,acc_bin_nonwave,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data(condn_data_nonwave, iterations);
[acc_nonwave_hat,train_permutations,acc_bin_nonwave_hat,bino_pdf,bino_pdf_chance] = ...
    accuracy_imagined_data(condn_data_nonwave_hat, iterations);


res=[];
for i=1:size(acc_nonwave,1)
    %tmp0=squeeze((acc_nonwave_least(i,:,:)));
    tmp=squeeze((acc_nonwave(i,:,:)));
    tmp1=squeeze((acc_wave(i,:,:)));
    tmp2=squeeze((acc_nonwave_hat(i,:,:)));
    %res(i,:) = [mean(diag(tmp0)) mean(diag(tmp)) mean(diag(tmp1))];
    res(i,:) = [ mean(diag(tmp)) mean(diag(tmp1)) mean(diag(tmp2))];
end
figure;boxplot(100*res)
xticks(1:3)
xticklabels({'Non wave epochs', 'Wave epochs', 'Trf. non wave'})
%xticklabels({'Most unstable nowave','Non wave epochs', 'Wave epochs'})
title('Trial Level Acc.')
%signrank(res(:,1),res(:,2))
ylim([40 100])

res=[];
for i=1:size(acc_nonwave,1)
    tmp=squeeze((acc_bin_nonwave(i,:,:)));
    tmp1=squeeze((acc_bin_wave(i,:,:)));
    res(i,:) = [mean(diag(tmp)) mean(diag(tmp1))];
end
figure;boxplot(res)
xticks(1:2)
xticklabels({'Non wave epochs', 'Wave epochs'})
signrank(res(:,1),res(:,2))
title('Bin Level Acc.')

%% ANALYSIS 4.9 (MAIN STORING DATA FOR WAVE EPOCHS AND AE TO UNDERSTAND
% REPRESENTATIONAL GEOMETRY OF WAVE AND NON WAVE EPOCHS). 

% get bad channels from earlier code on dim collapse
%B6
bad_ch = [ 15    24    78   100   103   107   143   146   155   185   253];

% B1
%bad_ch = [64	69	93	125	134	141	169	175	215	223	227	233	236	243];

%%%% STORING SINGLE TRIAL DATA FOR WAVES AND NON WAVES IN CL
condn_data={};k=1;
for days = 1:length(stats_cl_days)
    stats_cl = stats_cl_days{days};
    stats_cl_hg = stats_cl_hg_days{days};
    for i=1:length(stats_cl)
        tid=stats_cl(i).target_id;
        acc=stats_cl(i).accuracy;
        if tid<=num_targets

            % day information
            condn_data(k).day = days;

            % trial number
            condn_data(k).trial = k;

            % target information
            condn_data(k).targetID = tid;

            % trial accuracy information
            condn_data(k).accuracy = acc;

            % store wave data
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');

            % remove bad channels
            tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));


            % smoothing for B6 and B1 alone
            if strcmp(subj,'B1') || strcmp(subj,'B6')
                for j=1:size(tmp,2)
                    tmp(:,j) =smooth(tmp(:,j),10);
                end
            end
            condn_data(k).wave_neural = tmp';

            % store nonwave data
            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');

             % remove bad channels
            tmp(:,bad_ch) = 1e-4*randn(size(tmp,1),length(bad_ch));

            % smoothing for B6 and B1 alone
            if strcmp(subj,'B1') || strcmp(subj,'B6')
                for j=1:size(tmp,2)
                    tmp(:,j) =smooth(tmp(:,j),10);
                end
            end
            condn_data(k).nonwave_neural = tmp';

            % store wave stability values
            % stab = stats_cl(i).stab;
            % [out,st,stp] = wave_stability_detect(zscore(stab));
            % wave_stab=[];
            % for j=1:length(st)
            %     wave_stab=[wave_stab;stab(st(k):stp(k))];
            % end


            k=k+1;
        end
    end
end


% save
%save B3_Wave_NonWave_hG_For_AE condn_data -v7.3 
%save B1_Wave_NonWave_hG_For_AE condn_data -v7.3 
%save B6_Wave_NonWave_hG_For_AE condn_data -v7.3 

len=[];len1=[];
for i=1:length(condn_data)
    tmp=condn_data(i).wave_neural;
    len=[len;size(tmp,2)];
    tmp=condn_data(i).nonwave_neural;
    len1=[len1;size(tmp,2)];
end

disp('Section 4.9 finished running')

% % remove trials without any wave or non wave data (OPTIONAL)
% condn_data1={};k=1;
% for i=1:length(condn_data)
%     if ~isempty(condn_data(i).wave_neural)
%         condn_data1(k).neural = condn_data(i).wave_neural;
%         condn_data1(k).targetID = condn_data(i).targetID;
%         k=k+1;
%     end
% end
% condn_data=condn_data1;

%% ANALYSIS 5   (MAIN, IMPT)
% duty cycle within accurate and inaccurate trials

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate clicker')
load('B1_waves_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_days')
[res_days_B1, res_days_f_B1, res_days_d_B1] = get_duty_cycle(stats_cl_days);

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load('B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2.mat','stats_cl_days')
[res_days_B3, res_days_f_B3, res_days_d_B3] = get_duty_cycle(stats_cl_days);

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B6')
load('B6_waves_stability_hgFilterBank_PLV_AccStatsCL_v2_AllData.mat','stats_cl_days')
[res_days_B6, res_days_f_B6, res_days_d_B6] = get_duty_cycle(stats_cl_days(1:end-1));

% res_days_B1 = log(res_days_B1);
% res_days_B3 = log(res_days_B3);
% res_days_B6 = log(res_days_B6);

res_days = [res_days_B1;res_days_B3;res_days_B6];
figure;hold on
%b1
idx = [ones(size(res_days_B1,1),1) 2*ones(size(res_days_B1,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B1(:,1),50,'b','LineWidth',1)
scatter(idx(:,2),res_days_B1(:,2),50,'b',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B1(i,1),res_days_B1(i,2)],...
        'Color',[0 0 1 .25])
end

%b3
%figure;hold on
idx = [ones(size(res_days_B3,1),1) 2*ones(size(res_days_B3,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B3(:,1),50,'r','LineWidth',1)
scatter(idx(:,2),res_days_B3(:,2),50,'r',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B3(i,1),res_days_B3(i,2)],...
        'Color',[1 0 0 .25])
end

%b6
%figure;hold on
idx = [ones(size(res_days_B6,1),1) 2*ones(size(res_days_B6,1),1)];
idx = idx + 0.05*randn(size(idx));
scatter(idx(:,1),res_days_B6(:,1),50,'k','LineWidth',1)
scatter(idx(:,2),res_days_B6(:,2),50,'k',"filled",'LineWidth',1)
for i=1:size(idx,1)
    plot([idx(i,1),idx(i,2)],[res_days_B6(i,1),res_days_B6(i,2)],...
        'Color',[0.25 0.25 0.25 .25])
end
ylim([0.28 0.46])
xlim([.5 2.5])
xticks(1:2)
xticklabels({'Inaccurate Trials','Accurate Trials'})
ylabel('Duty Cycle')
plot_beautify

[p,h] = signrank(res_days(:,1),res_days(:,2))

%% ANALYSIS 6 (EXAMINING RAW STABILITY VALUES TO CV PREDICT WAVE EPOCHS)
% GETTING DATA FOR TRAINING CNN IN PYTORCH
%(MAIN)

% have to get it from the vector field in stats_cl
wave_data={};idx=1;
for days=1:length(stats_cl_days)    
    stats_cl = stats_cl_days{days};    
    for i=1:length(stats_cl)
        stab = stats_cl(i).stab;
        stab1 = zscore(stab(15:end));
        [out,st,stp] = wave_stability_detect(stab1);
        st = st+14;
        stp = stp+14;

        I = zeros(size(stab));
        for j=1:length(st)
            I(st(j):stp(j)) = 1;            
        end

        wave_data(idx).stab = stab;
        wave_data(idx).I = I;
        idx=idx+1;
    end
end

% first examining if there is a difference at all
wave_stab_val=[];
nonwave_stab_val=[];
for i=1:length(wave_data)
    tmp = wave_data(i).stab;
    I = wave_data(i).I;
    idx = find(I==1);
    idx0 = find(I==0);
    wave_stab_val = [wave_stab_val ;[mean(tmp(idx)) std(tmp(idx))]];
    nonwave_stab_val = [nonwave_stab_val;[mean(tmp(idx0)) std(tmp(idx0))]];
end

figure;
hold on
ksdensity(wave_stab_val(:,2))
ksdensity(nonwave_stab_val(:,2))
legend({'Wave','Non wave'})

figure;
hold on
plot(wave_stab_val(:,1),wave_stab_val(:,2),'.','MarkerSize',15)
plot(nonwave_stab_val(:,1),nonwave_stab_val(:,2),'.','MarkerSize',15)
legend({'Wave','Non wave'})
xlabel('Mean stability value')
ylabel('Std stability value')



% 5 bins, run over by 2 samples. 
% want to see if cnn model can completely distinguish b/w wave and non wave
% samples
ecog_grid1=ecog_grid;
aa1=(ecog_grid>=109) .* (ecog_grid<=112);
aa2=(ecog_grid>=114) .* (ecog_grid<=117);
aa3= logical( (ecog_grid>=119) .* (ecog_grid<=256) );
ecog_grid1(logical(aa1))=ecog_grid1(logical(aa1))-1;
ecog_grid1(logical(aa2))=ecog_grid1(logical(aa2))-2;
ecog_grid1(aa3)=ecog_grid1(aa3)-3;

%all_data = cell2mat(stats_cl_hg_days);
all_data = [cell2mat(stats_ol_hg_days) cell2mat(stats_cl_hg_days)];
%save all_data_B1_ol_cl ecog_grid1 all_data -v7.3


%% ANALYSIS 7 (MAIN) 
% getting data in terms of single sample mu complex data over grid (xtrain)
% and the computed 2d phase gradient (ytrain)

% continuation from analysis 6

ecog_grid1=ecog_grid;
aa1=(ecog_grid>=109) .* (ecog_grid<=112);
aa2=(ecog_grid>=114) .* (ecog_grid<=117);
aa3= logical( (ecog_grid>=119) .* (ecog_grid<=256) );
ecog_grid1(logical(aa1))=ecog_grid1(logical(aa1))-1;
ecog_grid1(logical(aa2))=ecog_grid1(logical(aa2))-2;
ecog_grid1(aa3)=ecog_grid1(aa3)-3;

parpool('threads')
all_data_hand = [cell2mat(stats_ol_hg_days) cell2mat(stats_cl_hg_days)];

Xtrain={};
Ytrain={};
labels=[];
k=1;
idx = randperm(length(all_data_hand),1e3);
idx =1:length(all_data_hand);
for i=1:length(idx)
    disp(i/length(idx)*100)
    tmp=all_data_hand(idx(i)).mu_wave;
    tmp = cell2mat(tmp');    
    ytrain_tmp=[];
    xtrain_tmp=[];
    parfor j=1:size(tmp,1)
        xph = tmp(j,:);
        xph=xph(ecog_grid1);
        xtrain_tmp(j,:,:) = xph;
        [planar_val,aa,bb] = planar_stats_muller(xph);   
        ytrain_tmp(j,:,:)=planar_val;
    end
    Ytrain{k} = ytrain_tmp;
    Xtrain{k} = xtrain_tmp;
    labels(k) = 1;
    k=k+1;

    tmp=all_data_hand(idx(i)).mu_nonwave;
    tmp = cell2mat(tmp');    
    ytrain_tmp=[];
    xtrain_tmp=[];
    parfor j=1:size(tmp,1)
        xph = tmp(j,:);
        xph=xph(ecog_grid1);
        xtrain_tmp(j,:,:) = xph;
        [planar_val,aa,bb] = planar_stats_muller(xph);   
        ytrain_tmp(j,:,:)=planar_val;
    end
    Ytrain{k} = ytrain_tmp;
    Xtrain{k} = xtrain_tmp;
    labels(k) = 0;
    k=k+1;
end

Xtrain=Xtrain';
Ytrain=Ytrain';

size(Xtrain)

%save Mu_Phase_Grad_Data_CNN_B6 Xtrain Ytrain labels -v7.3
save Mu_Phase_Grad_Data_CNN_B3_arrow_ALL Xtrain Ytrain labels -v7.3


%%
%%% ANALYSIS 2
%%% VARIANCE IS HIGHER DURING CL -> LOOK AT ITS FUNCTION
% look at the angle between the task subspace (1d line connecting the
% means) and the subspace of highest VAF and subspace of lowest VAF.
% Same time also look at the variance of the data projected onto the
% task subspace

%%% ANALYSIS 2
% dimensionality of the manifold to capture 75% VAF, OL and CL, waves and
% non-waves, within each condition: trial to trial variance within
% condition



res_days=[];pval=[];
parfor days=1:length(stats_cl_hg_days)
    stats_cl_hg = stats_cl_hg_days{days};
    D_wave=[];D_nonwave=[];res=[];
    for i=1:length(stats_cl_hg)
        if stats_cl_hg(i).target_id <=7
            tmp = stats_cl_hg(i).hg_wave;
            tmp = cell2mat(tmp');
            tmp = var(tmp,1);
            D_wave = cat(1,D_wave,tmp);

            tmp = stats_cl_hg(i).hg_nonwave;
            tmp = cell2mat(tmp');
            tmp = var(tmp,1); % or mean here
            D_nonwave = cat(1,D_nonwave,tmp);
        end
    end
    res = log([(var(D_wave,1))' (var(D_nonwave,1))']);
    % figure;
    % boxplot(res)
    [p,h] = signrank(res(:,1),res(:,2));
    pval(days) = ((p<0.05) * (median(res(:,1)) - median(res(:,2))))
    % xticks(1:2)
    % xticklabels({'Wave epochs','Non wave epochs'})
    % ylabel('Variability in mean activity across conditions')
    res_days =[res_days ;mean(res,1)];
end
[p,h] = signrank(res_days(:,1),res_days(:,2))
mean(res_days)

%%%%% (MAIN) looking at hg differences between two conditions, wave vs. non wave


figure;
boxplot(res)
[p,h] = signrank(res(:,1),res(:,2))
xticks(1:2)
xticklabels({'Wave epochs','Non wave epochs'})
ylabel('Pairwise Mahalanobis dist.')
title('B1 hG Decoding Information')
plot_beautify

figure;
boxplot(res_var)
[p,h] = signrank(res_var(:,1),res_var(:,2));
[h,p,tb,st]=ttest(res_var(:,1),res_var(:,2));
xticks(1:2)
xticklabels({'Wave epochs','Non wave epochs'})
ylabel('Task specific variance')
title('B1 hG Decoding Information')
plot_beautify
tmp=(res_var(:,1)-res_var(:,2))./res_var(:,1);
[p,h]=signrank(tmp);
figure;boxplot(tmp)
hline(0)



c1a = cov(act1) + 1e-6*eye(size(act1,2));
c1b = cov(act2) + 1e-6*eye(size(act2,2));
c1 = 0.5*(c1a+c1b);
c2a = cov(act1_nonwave) + 1e-6*eye(size(act1_nonwave,2));
c2b = cov(act2_nonwave) + 1e-6*eye(size(act2_nonwave,2));
c2 = 0.5*(c2a+c2b);

[v1,d1]=eig(c1);d1=diag(d1);
[v2,d2]=eig(c2);d2=diag(d2);
sum(d1)
sum(d2)
sum(log(d1))
sum(log(d2))

m1 = mean(act1) - mean(act2);
m2 = mean(act1_nonwave) - mean(act2_nonwave);
D1 = pdist([m1;v1(:,1)'],'cosine');
D2 = pdist([m2;v2(:,1)'],'cosine');
w1 = m1./norm(m1);
w2 = m2./norm(m2);
proj1a = act1 * w1';
proj1b = act2 * w1';
var_on_axis_wave = var([proj1a; proj1b]);
proj2a = act1_nonwave * w2';
proj2b = act2_nonwave * w2';
var_on_axis_nonwave = var([proj2a; proj2b]);


