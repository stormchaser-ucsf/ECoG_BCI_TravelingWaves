
% init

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

%% load data
root_path = '/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3/';
cd(root_path)
load session_data_B3
%load session_data_B3_Hand

load('ECOG_Grid_8596_000067_B3.mat')

% load B3_waves_3DArrow_stability_hgFilterBank_PLV_AccStatsCL_v2
% num_targets=7;

load B3_waves_Hand_stability_hgFilterBank_PLV_AccStatsCL_v2_PLVDelta
num_targets=12;



%% WHAT HAPPENS TO TRAVELING WAVE PHENOMENA ACROSS DAYS IN B3 HAND
% MU POWER BETWEEN WAVES AND NON WAVES
% PAC BETWEEN WAVES AND NON WAVES
% coeff var in inter wave intervals 

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load B3_waves_Hand_stability_hgFilterBank_PLV_AccStatsCL_v2_PLVDelta
%load B3_waves_Hand_stability_hgFilterBank_PLV_AccStatsCL_v2_PLVDelta_New

% does duty cycle change across days
raw_pgs_days=[];
dcyc_days_corr=[];
dcyc_days_err=[];
acc_days=[];
wav_dur=[];
wav_freq=[];
iwi_days=[];
iwi_num_days=[];
for i=1:length(stats_cl_days)
    a = stats_cl_days{i};
    l = round(length(a)/2);
    a = a(l+1:end);
    %a = a(end-24:end);
    dcyc_corr=[];
    dcyc_err=[];
    raw_pgs=[];
    iwi=[];
    acc_days(i) = mean([a(1:end).accuracy]);
    for j=1:length(a)
        tmp  = a(j).stab;
        [out,st,stp] = wave_stability_detect(zscore(tmp),0.0,3);
        %tmp = zscore(tmp);
        tmp_pgs=[];
        for k=1:length(out)
            tmp_pgs(k) =  mean(tmp(st(k):stp(k)-1));
        end
        raw_pgs = [raw_pgs mean(tmp_pgs)];
        %if a(j).accuracy==1
        %iwi = [iwi mean(diff(st))];
        x=stp(2:end) - st(1:end-1);
        iwi = [iwi (x)];
        %end

        % correct trials
        if a(j).accuracy==1 
            tmp = tmp(1:end);
            [out,st,stp] = wave_stability_detect(zscore(tmp),0.0,3);
            t = length(tmp) * 20/1e3;
            f = length(out)/t; % frequency/s
            d = mean(out) * 20/1e3; %duration in s
            dcyc_corr=[dcyc_corr f*d];
            wav_dur = [wav_dur mean(d)];
            wav_freq = [wav_freq mean(f)];
        end

        % incorrect trials
        if a(j).accuracy==0
            tmp = tmp(1:end);
            [out,st,stp] = wave_stability_detect(zscore(tmp),0.0,3);
            t = length(tmp) * 20/1e3;
            f = length(out)/t; % frequency/s
            d = mean(out) * 20/1e3; %duration in s
            dcyc_err=[dcyc_err f*d];
            wav_dur = [wav_dur mean(d)];
            wav_freq = [wav_freq mean(f)];
        end
    end
    dcyc_days_corr(i) = nanmean(dcyc_corr);
    dcyc_days_err(i) = nanmean(dcyc_err);
    raw_pgs_days(i) = std(raw_pgs);
    iwi_days(i) = std(iwi)/mean(iwi);%/length(iwi);
    iwi_num_days(i) = length(iwi);
end

figure;plot(iwi_days*1,'.','MarkerSize',20)
hold on
X = [ones(size(iwi_days,2),1) [1:size(iwi_days,2)]'];
%figure;plot(iwi_num_days,iwi_days*20,'.','MarkerSize',20)
%X = [ones(10,1) iwi_num_days(:)];
mdl = fitlm(X(:,2),iwi_days,'RobustOpts','on')
[b,bint,r,rint,stats] = regress(iwi_days',X);stats;
x = linspace(1,size(iwi_days,2),100);
yhat =  predict(mdl,x');
plot(x,yhat*1,'k','LineWidth',1)
xticks(1:10)
xlabel('Days')
ylabel('CV of Inter wave interval')
plot_beautify
title('B3 BCI Learning')

figure;plot(raw_pgs_days,'.','MarkerSize',20)
hold on
X = [ones(size(iwi_days,2),1) [1:size(iwi_days,2)]'];
%figure;plot(iwi_num_days,iwi_days*20,'.','MarkerSize',20)
%X = [ones(10,1) iwi_num_days(:)];
mdl = fitlm(X(:,2),raw_pgs_days,'RobustOpts','on')
[b,bint,r,rint,stats] = regress(raw_pgs_days',X);stats
x = linspace(1,size(iwi_days,2),100);
yhat =  predict(mdl,x');
plot(x,yhat*1,'k','LineWidth',1)
xticks(1:10)
xlabel('Days')
ylabel('Std. of raw PGS values')
plot_beautify
title('B3 BCI Learning')


figure;
boxplot([dcyc_days_corr'  dcyc_days_err'])
signrank(dcyc_days_corr' , dcyc_days_err')
figure;
plot(dcyc_days_err-dcyc_days_corr,'.','MarkerSize',20)
tmp = dcyc_days_corr - dcyc_days_err;
day = (1:length(tmp))';
mdl = fitlm(day,tmp,'RobustOpts','on')
bhat = mdl.Coefficients.Estimate;
xhat = linspace(1,10,100);
yhat = predict(mdl,xhat(:));

figure;
boxplot(wav_freq,'Symbol','')
ylabel('No. of waves/sec (freq)')
plot_beautify
ylim([1 3.5])
xticks ''
xlim([.85 1.15])
figure;
boxplot(wav_dur*1e3,'Symbol','')
ylabel('Wave duration (ms)')
plot_beautify
ylim([50 400])
xticks ''
xlim([.85 1.15])
bb = sort(bootstrp(1000,@mean,wav_freq));
fprintf('Freq stats:\n mean = %.4f, 95 percent C.I. lower is %.4f, upper is  %.4f\n', ...
    mean(wav_freq),bb(25),bb(975));
bb = sort(bootstrp(1000,@mean,wav_dur))*1e3;
fprintf('Duration stats:\n mean = %.4f, 95 percent C.I. lower is %.4f, upper is  %.4f\n', ...
    1e3*mean(wav_dur),bb(25),bb(975));

%%%% does mu PAC difference between wave and nonwave epochs change across days
[res_days_B3] = get_plv_waves(stats_cl_hg_days,ecog_grid,cortex,elecmatrix);
[p,h,stats] = signrank(res_days_B3(:,1),res_days_B3(:,2),'method','approximate');
figure;
boxplot(res_days_B3);
xticks(1:2)
xticklabels({'Waves','Nonwaves'})
ylabel('Mu-hG PAC')
plot_beautify

% plot regression lines and interaction effect
[mdl1,mdl2]=plot_B3Hand_BCI_wave_nonwave_interaction(res_days_B3);
n = size(res_days_B3,1);
Day = [(1:n)'; (1:n)'];
WaveState = categorical([zeros(n,1); ones(n,1)], ...
    [0 1], {'NonWave','Wave'});
DayID = categorical(Day);
PAC = [res_days_B3(:,2); res_days_B3(:,1)];
tbl = table(Day, WaveState, DayID, PAC);
%tbl.Day = tbl.Day - 1;
lme = fitlme(tbl, 'PAC ~ Day * WaveState + (1|DayID)')
disp(anova(lme))
disp(lme.Coefficients)


%tmp = (res_days_B3(:,1) - res_days_B3(:,2))./(res_days_B3(:,2));
tmp = (res_days_B3(:,1) - res_days_B3(:,2));
%tmp = tmp(:)*100;
day = (1:length(tmp))';
mdl = fitlm(day,tmp,'RobustOpts','on')
bhat = mdl.Coefficients.Estimate;
xhat = linspace(1,length(tmp),100);
yhat = predict(mdl,xhat(:));

figure;plot(tmp,'.','MarkerSize',30)
hold on
plot(xhat,yhat,'k','LineWidth',1);
xticks(1:length(tmp))
xlabel('Days')
ylabel('Difference in PAC b/w Waves and Non-waves')
xlim([0.5 length(tmp)+0.5])
plot_beautify

% slope and stats
beta  = mdl.Coefficients.Estimate(2);
SE    = mdl.Coefficients.SE(2);
tstat = mdl.Coefficients.tStat(2);
pval  = mdl.Coefficients.pValue(2);
fprintf('slope = %.4f +/- %.4f SE, t = %.3f, p = %.4g\n', ...
    beta,SE,tstat,pval);



%%%% does mu power difference between wave and nonwave epochs change across days
mu_wave_pow_days=[];
mu_nonwave_pow_days=[];
for i=1:length(stats_cl_hg_days)
    a = stats_cl_hg_days{i};
    l = round(length(a)/2);
    a = a(l+1:end);
    wave_pow=[];
    nonwave_pow=[];
    for j=1:length(a)

        % no duration matchhing
        % tmp = abs(cell2mat(a(j).mu_wave'));
        % wave_pow = [wave_pow mean(tmp(:))];
        % 
        % tmp = abs(cell2mat(a(j).mu_nonwave'));
        % nonwave_pow = [nonwave_pow mean(tmp(:))];

        % duration matching
        tmp1 = abs(cell2mat(a(j).mu_wave'));
        tmp2 = abs(cell2mat(a(j).mu_nonwave'));
        if size(tmp1,1) > size(tmp2,1)
            nonwave_pow = [nonwave_pow mean(tmp2(:))];
            l = size(tmp2,1);
            x=[];
            parfor k=1:500
                xx = randperm(size(tmp1,1),l);
                xx = tmp1(xx,:);
                x(k) = mean(xx(:));
            end
            wave_pow = [wave_pow mean(x)];

        elseif  size(tmp1,1) < size(tmp2,1)
            wave_pow = [wave_pow mean(tmp1(:))];
            l = size(tmp1,1);
            x=[];
            parfor k=1:500
                xx = randperm(size(tmp2,1),l);
                xx = tmp2(xx,:);
                x(k) = mean(xx(:));
            end
            nonwave_pow = [nonwave_pow mean(x)];

        elseif  size(tmp1,1) == size(tmp2,1)
            wave_pow = [wave_pow mean(tmp1(:))];
            nonwave_pow = [nonwave_pow mean(tmp2(:))];

        end
    end
    mu_wave_pow_days(i) = median(wave_pow);
    mu_nonwave_pow_days(i) = median(nonwave_pow);
end

figure;
boxplot([mu_wave_pow_days' mu_nonwave_pow_days'],'Whisker',2.5)
xticks(1:2)
xticklabels({'Waves','Nonwaves'})
ylabel('Mu Power (z)')
plot_beautify
[p,h,stats] = signrank(mu_wave_pow_days,mu_nonwave_pow_days,'method','approximate');

% plot regression lines and interaction effect
res_days_B3_pow = [mu_wave_pow_days' mu_nonwave_pow_days'];
[mdl1,mdl2]=plot_B3Hand_BCI_wave_nonwave_interaction(res_days_B3_pow);
n = size(res_days_B3_pow,1);
Day = [(1:n)'; (1:n)'];
WaveState = categorical([zeros(n,1); ones(n,1)], ...
    [0 1], {'NonWave','Wave'});
DayID = categorical(Day);
PAC = [res_days_B3_pow(:,2); res_days_B3_pow(:,1)];
tbl = table(Day, WaveState, DayID, PAC);
%tbl.Day = tbl.Day - 1;
lme = fitlme(tbl, 'PAC ~ Day * WaveState + (1|DayID)');
disp(anova(lme))
%disp(lme.Coefficients)

%tmp = (res_days_B3(:,1) - res_days_B3(:,2))./(res_days_B3(:,2));
tmp = (res_days_B3_pow(:,1) - res_days_B3_pow(:,2));
%tmp = tmp(:)*100;
day = (1:length(tmp))';
mdl = fitlm(day,tmp,'RobustOpts','on')
bhat = mdl.Coefficients.Estimate;
xhat = linspace(1,length(tmp),100);
yhat = predict(mdl,xhat(:));
figure;plot(tmp,'.','MarkerSize',30)
hold on
plot(xhat,yhat,'k','LineWidth',1);
xticks(1:length(tmp))
xlabel('Days')
ylabel('Delta Mu Power  Waves - NonWaves')
xlim([0.5 length(tmp)+0.5])
plot_beautify
ylim([.02 .12])
% 
% figure;
% plot(mu_wave_pow_days - mu_nonwave_pow_days,'.','MarkerSize',30)

tmp = (mu_wave_pow_days - mu_nonwave_pow_days);
%tmp = tmp(:)*100;
day = (1:length(tmp))';
mdl = fitlm(day,tmp,'RobustOpts','on')
bhat = mdl.Coefficients.Estimate;
xhat = linspace(1,length(tmp),100);
yhat = predict(mdl,xhat(:));

figure;plot(tmp,'.','MarkerSize',30)
hold on
plot(xhat,yhat,'k','LineWidth',1);
xticks(1:length(tmp))
xlabel('Days')
ylabel('Delta Mu Power  Waves - NonWaves')
xlim([0.5 length(tmp)+0.5])
plot_beautify
ylim([0.02 0.12])

save res_days_B3_WavesNonWaves_Pow_ChangesAcrossDays res_days_B3_pow -v7.3

% does hG decoding information over m1 and pmd channels increase more
% across-days during nonwave as compared to wave

% 
elec=[137	143	148	152	155
159	160	30	28	25
134	140	170	174	178
49	45	41	38	35
221	62	59	56	52
205	208	211	214	218
70	66	194	198	202];
md_wave=[];
md_nonwave=[];
for i=1:length(stats_cl_hg_days)
    a = stats_cl_hg_days{i};
    l = round(length(a)/2);
    a = a(l+1:end);
    data_wave={};
    data_nonwave={};
    for idx=1:12
        tmp_data=[];
        tmp_data_nw=[];
        for j=1:length(a)
            if a(j).target_id == idx
                tmp = cell2mat(a(j).hg_wave');
                tmp_data = [tmp_data;tmp];

                tmp = cell2mat(a(j).hg_nonwave');
                tmp_data_nw = [tmp_data_nw;tmp];
            end
        end


end




%% PLOTTING AS SVG


cd('C:\Users\nikic\Documents\Ganguly lab\ECoG BCI\BCI_Paper_Waves_Hand\Paper_text\Figures_New_v2\Figure5\')

% svg
set(gcf,'PaperPositionMode','auto');
print(gcf,'B3_Hand_Delta_MuPower_WavesVsNonwaves_Regression_v2.svg','-dsvg','-painters','-r300');
    
% png
set(gcf,'PaperPositionMode','auto');
print(gcf,'B3_BrainElec.png','-dpng','-r500');

