% B3 competing oscillatory dynamics results
% also look at ECoG_Hand_Analyses_B3 
% and 
% ECoG_Hand_Analyses_B3_DecodingInfoVsPAC
% code in those files are used for plotting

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

%% Extracting power in mu across sessions b3 hand
% AND ALSO ERPs

% get all closed-loop trials for B3 hand. Each day, compute average power
% across trials per channel during state 3. This gives boxplot per day.

% load
cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load B3_waves_Hand_stability_hgFilterBank_PLV_AccStatsCL_v2_PLVDelta


% at each channel, get the average mu power across trials for each session
bpFilt = designfilt('bandpassiir','FilterOrder',4, ...
    'HalfPowerFrequency1',7,'HalfPowerFrequency2',10, ...
    'SampleRate',1e3);

state_pow_days_ol={};
state_pow_days_cl={};
erps={};
erps_day1={};
erps_day10={};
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
    %online_idx = [batch_idx batch_idx1];



    %%%%%% get imagined data files
    folders = session_data(days).folders(imag_idx);
    day_date = session_data(days).Day;
    files=[];
    for ii=1:length(folders)
        folderpath = fullfile(root_path, day_date,'HandImagined',folders{ii},'Imagined');
        %folderpath = fullfile(root_path, day_date,'Robot3DArrow',folders{ii},'Imagined');
        %cd(folderpath)
        files = [files;findfiles('mat',folderpath)'];
    end

    state_pow = get_state_pow(files,bpFilt);
    %title(['Day ' num2str(days) ' OL'])
    state_pow_days_ol{days}=state_pow;
    


    %%%%%% get online data files %%%%%
    folders = session_data(days).folders(online_idx);
    day_date = session_data(days).Day;
    files=[];
    for ii=1:length(folders)
        folderpath = fullfile(root_path, day_date,'HandOnline',folders{ii},'BCI_Fixed');
        %folderpath = fullfile(root_path, day_date,'Robot3DArrow',folders{ii},'BCI_Fixed');
        %cd(folderpath)
        files = [files;findfiles('mat',folderpath)'];
    end


    [state_pow,erps,acc,lfp_epochs] = get_state_pow(files,bpFilt);
    %title(['Day ' num2str(days) ' CL'])
    state_pow_days_cl{days}=state_pow;
    if days==1
        erps_day1 = erps;
    end

    if days==10
        erps_day10 = erps;
    end  
end


% lfp_epochs is a cell with each cell TXCh data matrix
Fs=1e3;
bad_chI = ones(256,1);
bad_chI([108 113 118])=0;
save lfp_epochs_BCI lfp_epochs Fs bad_chI -v7.3 


%save mu_state_power_B3 state_pow_days_cl state_pow_days_ol -v7.3

% plot ERPs from a day with high mu
% think you will have to renormalize here to the first 500ms or so and then
% ensure that the y mag does not cross boxplot values
erp=[];
parfor i=1:length(erps)
    tmp = erps{i};
    %tmp = tmp(501:end,:); % removing the first 500ms. 
    tmp = tmp(1:end,:); % removing the first 500ms. 
    tmp = detrend(tmp);
    for j=1:size(tmp,2)
        tmp(:,j) = smooth(tmp(:,j),10);
    end
    %m = mean(tmp(1:500,:),1);
    %s = std(tmp(1:500,:),1);
    m = mean(tmp(1:1000,:),1);
    s = std(tmp(1:1000,:),1);
    tmp = (tmp-m)./s;
    %tmp = tmp(:,ecog_grid);
    
    % earlier with full data
    % first 1800ms are basically rest plus cue
    %tmp = tmp(1:3800,:);

    % after removing first 500ms and re zscoring 
    % first 500ms is state 1, then 800ms if state 2 i.e, 1300ms
    % take the next 3s of data ie 1300+3000 = 4300ms    
    %tmp = tmp(1:4300,:);
    %erp(i,:,:) = tmp;

    % if not removing first 500ms, then first 1000ms is state 1, then 800ms
    % is state 2 and then the next 3s is state 3 1800 + 3000 = 4800
    tmp = tmp(1:4800,:);
    erp(i,:,:) = tmp;
end

x = squeeze(mean(erp,1));
figure;plot(mean(x,2));
xlim([500 4800])
xx = mean(x(1301:end,:),1);

figure;imagesc(xx(ecog_grid))

% get ERPs in a few channels
figure
ch=[116 201];
for i=1:length(ch)
    subplot(2,1,i)
    mu_ep1 = squeeze((erp(:,:,ch(i))))';
    tt = linspace(-1.3,3,size(mu_ep1,1));
    m = mean(mu_ep1,2);
    mb = sort(bootstrp(1000,@mean,mu_ep1'));
    [fillhandle,msg]=jbfill(tt,(mb(25,:)),(mb(975,:))...
        ,[0.2 0.2 0.8],[0.2 0.2 0.8],1,.25);
    hold on
    plot(tt,m,'Color','b','LineWidth',1)
    xlim([-1.3 2.5])
    %xticks([-1.3 -0.8:0.8:2.5])
    xticks([-1:0.5:2.5])
    ylim([-0.5 2.0])
    vline([-0.8 0],'--k')
    hline(0)    
    xlabel('Time (s)')
    ylabel('Z score')
    plot_beautify    
end

%%%% CODE SNIPPET TO PLOT ERPS COMPARING DAY 1 AND DAY 10 SINGLE CHANNEL  
% plot ERPs from day 1 and ERPs from day 10 (highest channel value)
% day 1 examine which ERP has highest value 
erp1=[];
erp10=[];
parfor i=1:length(erps_day10)
    tmp = erps_day10{i};
    tmp = tmp(501:end,:); % removing the first 500ms. 
    %tmp = tmp(1:end,:); % removing the first 500ms. 
    tmp = detrend(tmp);
    for j=1:size(tmp,2)
        tmp(:,j) = smooth(tmp(:,j),10);
    end
    m = mean(tmp(1:500,:),1);
    s = std(tmp(1:500,:),1);
    %m = mean(tmp(1:1000,:),1);
    %s = std(tmp(1:1000,:),1);
    tmp = (tmp-m)./s;
    %tmp = tmp(:,ecog_grid);
    
    % earlier with full data
    % first 1800ms are basically rest plus cue
    %tmp = tmp(1:3800,:);

   
    % after removing first 500ms and re zscoring 
    % first 500ms is state 1, then 800ms if state 2 i.e, 1300ms
    % take the next 3s of data ie 1300+3000 = 4300ms    
    tmp = tmp(1:4300,:);
    %erp(i,:,:) = tmp;

    % if not removing first 500ms, then first 1000ms is state 1, then 800ms
    % is state 2 and then the next 3s is state 3 1800 + 3000 = 4800
    %tmp = tmp(1:4800,:);
    erp10(i,:,:) = tmp;    
end
%1301 to end is state3
tmp = squeeze(mean(erp1(:,1301:end,:),1));
tmp1 = squeeze(mean(tmp,1));
[aa bb] = sort(tmp1,'descend');
aa(1:5)
bb(1:5)

% day 1 it is channel 53
% day 10 it is channel 201
% get ERPs
figure
%ch=[167 201];
ch=[167 57];
for i=1:length(ch)
    subplot(2,1,i)
    if i==1
        mu_ep1 = squeeze((erp1(:,:,ch(i))))';
    elseif i==2
        mu_ep1 = squeeze((erp10(:,:,ch(i))))';
    end
    tt = linspace(-1.3,3,size(mu_ep1,1));
    m = mean(mu_ep1,2);
    mb = sort(bootstrp(1000,@mean,mu_ep1'));
    [fillhandle,msg]=jbfill(tt,(mb(25,:)),(mb(975,:))...
        ,[0.2 0.2 0.8],[0.2 0.2 0.8],1,.25);
    hold on
    plot(tt,m,'Color','b','LineWidth',1)
    xlim([-1.3 2.5])
    %xticks([-1.3 -0.8:0.8:2.5])
    xticks([-1:0.5:2.5])    
    ylim([-0.5 2.75])
    vline([-0.8 0],'--k')
    hline(0)    
    xlabel('Time (s)')
    ylabel('Z score')
    plot_beautify    
end

%%%%% CODE END %%%%

% 
% tmp=state_pow(:,2)';
% tmp1 = [tmp(1:107) 0 tmp(108:111) 0  tmp(112:115) 0 ...
%     tmp(116:end)];
% 
% figure;imagesc(tmp1(ecog_grid))

days=1:10;
pow=[];
pval=[];zval=[];
for i=1:10
    tmp = state_pow_days_cl{i};
    pow(:,i) = tmp(:,3);
    [p,h,stats]=signrank(tmp(:,3));
    pval(i) = p;
    zval(i) = stats.zval;
end
figure;
boxplot(pow,'Whisker',2)
%boxplot(pow)
ylabel('Z-score')
title('Mu power during BCI control')
xlabel('Days')
xticks(1:10)
plot_beautify
hline(0)
ylim([-.201 1.701])
yticks([-.2:.4:1.8])

% stats 
[pfdr,pmask] = fdr(pval,0.05);

% sigmoid early vs. late
x=1:10;
y=median(pow);
ft = fittype('L/(1+exp(k*(x-x0)))', 'independent','x', 'coefficients',{'L','k','x0'});
opts = fitoptions(ft);
opts.StartPoint = [max(y) 1 median(x)];
opts.Lower = [0 0 0];
opts.Upper = [1 10 10];
[mdl,gof] = fit(x',y',ft,opts);
R2 = gof.rsquare;

parfor i=1:1000
    xx = randperm(10);    
    [mdlb,gofb] = fit(xx',y',ft,opts);    
    r2boot(i) = gofb.rsquare;
end
figure;hist(abs(r2boot),50)
vline(R2,'r')
sum(r2boot>R2)/length(r2boot)

xx=linspace(1,10,100);
yhat = feval(mdl,xx');
figure;
hold on
boxplot(pow)
plot(x,y,'.b','MarkerSize',20)
plot(xx,yhat,'k','LineWidth',1)
xlabel('Days')
ylabel('Mu power (z)')
plot_beautify


% splitting early vs late as two groups
early_pow = pow(:,1:5);
late_pow = pow(:,6:end);
figure;
boxplot([early_pow(:) late_pow(:)],'Whisker',2)
ylabel('Z-score')
xticks(1:2)
xticklabels({'1st 5 Days','2nd 5 Days'})
plot_beautify
hline(0)
ylim([-.201 1.701])
yticks([-.2:.4:1.8])

% linear mixed effect model between early and late
%( my version)

day_name = repelem(1:10,253)';
mu_pow = [early_pow(:);late_pow(:)];
grp  = [zeros(size(early_pow(:)));ones(size(late_pow(:)))];
data = table(mu_pow,grp,day_name);
% fit
lme = fitlme(data,'mu_pow ~  grp + (1|day_name) ');
disp(lme)
disp(lme.Coefficients)




%% ANOVA-style test of fixed effect
disp(anova(lme))

%% WHAT HAPPENS TO TRAVELING WAVE PHENOMENA ACROSS DAYS IN B3 HAND


cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
load B3_waves_Hand_stability_hgFilterBank_PLV_AccStatsCL_v2_PLVDelta

% does duty cycle change across days
dcyc_days_corr=[];
dcyc_days_err=[];
acc_days=[];
for i=1:length(stats_cl_days)
    a = stats_cl_days{i};
    l = round(length(a)/2);
    a = a(l+1:end);
    %a = a(end-24:end);
    dcyc_corr=[];
    dcyc_err=[];
    acc_days(i) = mean([a(1:end).accuracy]);
    for j=1:length(a)
        tmp  = a(j).stab;
        % correct trials
        if a(j).accuracy==1 
            tmp = tmp(1:end);
            [out,st,stp] = wave_stability_detect(zscore(tmp));
            t = length(tmp) * 20/1e3;
            f = length(out)/t; % frequency/s
            d = mean(out) * 20/1e3; %duration in s
            dcyc_corr=[dcyc_corr f*d];
        end

        % incorrect trials
        if a(j).accuracy==0
            tmp = tmp(1:end);
            [out,st,stp] = wave_stability_detect(zscore(tmp));
            t = length(tmp) * 20/1e3;
            f = length(out)/t; % frequency/s
            d = mean(out) * 20/1e3; %duration in s
            dcyc_err=[dcyc_err f*d];
        end
    end
    dcyc_days_corr(i) = mean(dcyc_corr);
    dcyc_days_err(i) = mean(dcyc_err);
end

figure;
boxplot([dcyc_days_corr'  dcyc_days_err'])
figure;
plot(dcyc_days_corr-dcyc_days_err,'.','MarkerSize',20)
tmp = dcyc_days_corr - dcyc_days_err;
day = (1:length(tmp))';
mdl = fitlm(day,tmp,'RobustOpts','on')
bhat = mdl.Coefficients.Estimate;
xhat = linspace(1,10,100);
yhat = predict(mdl,xhat(:));


%%% getting the best model
err=1;iter=0;
while err > 4e-4 
    iter=iter+1;
    [res_days_B3] = get_plv_waves(stats_cl_hg_days,ecog_grid,cortex,elecmatrix);
    %tmp = (res_days_B3(:,1) - res_days_B3(:,2))./(res_days_B3(:,2));
    tmp = (res_days_B3(:,1) - res_days_B3(:,2));
    %tmp = tmp(:)*100;
    day = (1:length(tmp))';
    mdl = fitlm(day,tmp,'RobustOpts','on')
    close all
    beta  = mdl.Coefficients.Estimate(2);
    err = abs(-2.2e-3 - beta);    
end



%%%% does mu PAC difference between wave and nonwave epochs change across days
[res_days_B3] = get_plv_waves(stats_cl_hg_days,ecog_grid,cortex,elecmatrix);
%tmp = (res_days_B3(:,1) - res_days_B3(:,2))./(res_days_B3(:,2));
tmp = (res_days_B3(:,1) - res_days_B3(:,2));
%tmp = res_days_B3(:,1);
%tmp = res_days_B3(:,2);
%tmp = tmp(:)*100;
day = (1:length(tmp))';
mdl = fitlm(day,tmp,'RobustOpts','on')
bhat = mdl.Coefficients.Estimate;
xhat = linspace(1,10,100);
yhat = predict(mdl,xhat(:));

figure;plot(tmp,'.','MarkerSize',30)
hold on
plot(xhat,yhat,'k','LineWidth',1);
xticks(1:10)
xlabel('Days')
ylabel('Delta Mu-hG PAC Waves - NonWaves')
xlim([0.5 10.5])
plot_beautify

% slope and stats
beta  = mdl.Coefficients.Estimate(2);
SE    = mdl.Coefficients.SE(2);
tstat = mdl.Coefficients.tStat(2);
pval  = mdl.Coefficients.pValue(2);
fprintf('slope = %.4f +/- %.4f SE, t = %.3f, p = %.4g\n', ...
    beta,SE,tstat,pval);
ylim([-0.02 0.03])

% plotting slopes individually
tmp = (res_days_B3(:,1));
mdl_wave = fitlm(day,tmp,'RobustOpts','on');
yhat_wave = predict(mdl_wave,xhat(:));
tmp1 = (res_days_B3(:,2));
mdl_nonwave = fitlm(day,tmp1,'RobustOpts','on');
yhat_nonwave = predict(mdl_nonwave,xhat(:));
figure;hold on
plot(xhat,yhat_wave,'b','LineWidth',1);
plot(xhat,yhat_nonwave,'r','LineWidth',1);
plot(tmp,'.b','MarkerSize',30)
plot(tmp1,'.r','MarkerSize',30)
xticks(1:10)
xlabel('Days')
ylabel('Delta Mu-hG PAC Waves - NonWaves')
xlim([0.5 10.5])
legend({'Wave','Nonwave','Wave','Nonwave'})
plot_beautify

% are the slopes different?
stat = abs(mdl_wave.Coefficients.Estimate(2) - mdl_nonwave.Coefficients.Estimate(2));
boot=[];
ydata = res_days_B3(:);
l = length(day);
parfor iter = 1:1000
    ytmp = ydata(randperm(numel(ydata)));
    tmpb1 = ytmp(1:l);
    tmpb2 = ytmp(l+1:end);
    mdlb1 = fitlm(day,tmpb1,'RobustOpts','on');
    mdlb2 = fitlm(day,tmpb2,'RobustOpts','on');
    boot(iter) = ...
        abs(mdlb1.Coefficients.Estimate(2) - mdlb2.Coefficients.Estimate(2));
end
figure;
hist(boot)
vline(stat)


%%%% does mu power difference between wave and nonwave epochs change across days
mu_wave_pow_days=[];
mu_nonwave_pow_days=[];
for i=1:length(stats_cl_hg_days)
    a = stats_cl_hg_days{i};
    % l = round(length(a)/2);
    % a = a(l+1:end);
    wave_pow=[];
    nonwave_pow=[];
    for j=1:length(a)
        tmp = abs(cell2mat(a(j).mu_wave'));
        wave_pow = [wave_pow mean(tmp(:))];

        tmp = abs(cell2mat(a(j).mu_nonwave'));
        nonwave_pow = [nonwave_pow mean(tmp(:))];
    end

    mu_wave_pow_days(i) = median(wave_pow);
    mu_nonwave_pow_days(i) = median(nonwave_pow);

end

figure;
boxplot([mu_wave_pow_days' mu_nonwave_pow_days'])
% 
% figure;
% plot(mu_wave_pow_days - mu_nonwave_pow_days,'.','MarkerSize',30)

tmp = (mu_wave_pow_days - mu_nonwave_pow_days);
%tmp = mu_nonwave_pow_days;
%tmp = mu_wave_pow_days;
%tmp = tmp(:)*100;
day = (1:length(tmp))';
mdl = fitlm(day,tmp,'RobustOpts','on')
bhat = mdl.Coefficients.Estimate;
xhat = linspace(1,10,100);
yhat = predict(mdl,xhat(:));

figure;plot(tmp,'.','MarkerSize',30)
hold on
plot(xhat,yhat,'k','LineWidth',1);
xticks(1:10)
xlabel('Days')
ylabel('Delta Mu Power  Waves - NonWaves')
xlim([0.5 10.5])
plot_beautify
ylim([0.02 0.12])

% plotting slopes individually
tmp = (mu_wave_pow_days);
mdl_wave = fitlm(day,tmp,'RobustOpts','on');
yhat_wave = predict(mdl_wave,xhat(:));
tmp1 = (mu_nonwave_pow_days);
mdl_nonwave = fitlm(day,tmp1,'RobustOpts','on');
yhat_nonwave = predict(mdl_nonwave,xhat(:));
figure;hold on
plot(xhat,yhat_wave,'b','LineWidth',1);
plot(xhat,yhat_nonwave,'r','LineWidth',1);
plot(tmp,'.b','MarkerSize',30)
plot(tmp1,'.r','MarkerSize',30)
xticks(1:10)
xlabel('Days')
ylabel('Delta Mu-hG PAC Waves - NonWaves')
xlim([0.5 10.5])
legend({'Wave','Nonwave','Wave','Nonwave'})
plot_beautify


% doing stats to infer the interaction effect
n=length(day);
Day = [(1:n)'; (1:n)'];
WaveState = categorical([zeros(n,1); ones(n,1)], ...
    [0 1], {'NonWave','Wave'});
DayID = categorical(Day);
MuPower = [mu_nonwave_pow_days(:); mu_wave_pow_days(:)];
MuPAC = [res_days_B3(:,2); res_days_B3(:,1)];
tbl = table(Day, WaveState, DayID, MuPower, MuPAC);

tbl.Day = tbl.Day - 1;
lme_power = fitlme(tbl, ...
    'MuPower ~ Day * WaveState + (1|DayID)');
lme_pac = fitlme(tbl, ...
    'MuPAC ~ Day * WaveState + (1|DayID)');

disp(lme_power.Coefficients)
disp(lme_pac.Coefficients)

%% 3D logistic surface
%clear
%clc
cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')
%load mu_power_waves_vs_nonwaves_B3_Hand
load mu_power_waves_B3_Hand
x1 = mu_power_waves_B3_Hand;
%load mu_pac_waves_vs_nonwaves_B3_Hand
load mu_pac_waves_B3_Hand
x2 = mu_pac_waves_B3_Hand;
load B3_CL_HandAccDays
y = acc/100;

% Linear regression with robust fitting options

x1 = x1(:);
x2 = x2(:);
y = y(:);

n = length(y);

% Regression method
method = 'huber';    % 'ols', 'bisquare', 'huber'

% Predictor matrix
X = [x1 x2];

% Design matrix with intercept
A = [ones(n,1) X];

% Fit regression model

switch method

    case 'ols'
        b = A\y;
        weights = ones(n,1);

    case 'bisquare'
        [b,stats] = robustfit(X,y,'bisquare',4.685);
        weights = stats.w;

    case 'huber'
        [b,stats] = robustfit(X,y,'huber',1.345);
        weights = stats.w;

end

% Predicted accuracy
ypred = A*b;

% Mean squared error
MSE_real = mean((y-ypred).^2);

% Intercept-only model
MSE_null = mean((y-mean(y)).^2);

% R-squared
R2 = 1 - MSE_real/MSE_null;

% Plot regression surface

[X1,X2] = meshgrid(linspace(min(x1),max(x1),100), ...
                   linspace(min(x2),max(x2),100));

Y = b(1) + b(2)*X1 + b(3)*X2;

figure;
surf(X1,X2,Y, ...
    'EdgeColor','none', ...
    'FaceAlpha',0.65);

hold on;
scatter3(x1,x2,y,80,'k','filled');

% Plot residuals
for i = 1:n

    plot3([x1(i) x1(i)], ...
          [x2(i) x2(i)], ...
          [y(i) ypred(i)],'k--');

end

xlabel('Predictor 1');
ylabel('Predictor 2');
zlabel('Decoding accuracy');

colormap(turbo);
colorbar;
clim([0 1]);
zlim([0 1]);

view(45,30);
set(gca,'FontSize',14);
grid on;
box on;

title(sprintf('%s regression: R^2 = %.3f',method,R2));

% Permutation test


nIter = 10000;
R2_shuffle = zeros(nIter,1);

% Generate permutations in advance for reproducibility
permIdx = zeros(n,nIter);

for i = 1:nIter
    permIdx(:,i) = randperm(n)';
end

parfor i = 1:nIter

    % Shuffle accuracy values
    ys = y(permIdx(:,i));

    % Refit regression model
    switch method

        case 'ols'
            bs = A\ys;

        case 'bisquare'
            bs = robustfit(X,ys,'bisquare',4.685);

        case 'huber'
            bs = robustfit(X,ys,'huber',1.345);

    end

    % Predictions
    yhat = A*bs;

    % Compute shuffled R-squared
    R2_shuffle(i) = 1 - mean((ys-yhat).^2)/MSE_null;

end

% Permutation significance
pval = (1 + sum(R2_shuffle >= R2))/(nIter+1);

% Plot null distribution

figure;
histogram(R2_shuffle,30, ...
    'FaceColor',[0.6 0.6 0.6], ...
    'EdgeColor','none');

hold on;
xline(R2,'r','LineWidth',3);

xlabel('R^2');
ylabel('Permutation count');
title(sprintf('%s regression: p = %.4f',method,pval));

set(gca,'FontSize',14);
box off;

% Display results

fprintf('\nRegression method: %s\n',method);
fprintf('Intercept:      %.5f\n',b(1));
fprintf('Beta 1:         %.5f\n',b(2));
fprintf('Beta 2:         %.5f\n',b(3));
fprintf('MSE:            %.5f\n',MSE_real);
fprintf('R-squared:      %.5f\n',R2);
fprintf('Permutation p:  %.5f\n',pval);

% Plot robust regression weights

figure;
bar(weights,'FaceColor',[0.3 0.3 0.3]);

xlabel('Observation');
ylabel('Regression weight');
ylim([0 1.1]);
xticks(1:n);

set(gca,'FontSize',14);
box off;

title(sprintf('%s regression weights',method));

% Simple linear regression for individual predictors

for j = 1:2

    x = X(:,j);
    Aj = [ones(n,1) x];

    switch method

        case 'ols'
            bj = Aj\y;

        case 'bisquare'
            bj = robustfit(x,y,'bisquare',4.685);

        case 'huber'
            bj = robustfit(x,y,'huber',1.345);

    end

    R2_j = 1 - mean((y-Aj*bj).^2)/MSE_null;

    R2_j_shuffle = zeros(nIter,1);

    parfor i = 1:nIter

        ys = y(permIdx(:,i));

        switch method

            case 'ols'
                bs = Aj\ys;

            case 'bisquare'
                bs = robustfit(x,ys,'bisquare',4.685);

            case 'huber'
                bs = robustfit(x,ys,'huber',1.345);

        end

        R2_j_shuffle(i) = ...
            1 - mean((ys-Aj*bs).^2)/MSE_null;

    end

    p_j = (1 + sum(R2_j_shuffle >= R2_j))/(nIter+1);

    % Plot fitted regression line
    xx = linspace(min(x),max(x),100);
    yy = bj(1) + bj(2)*xx;

    figure;
    scatter(x,y,80,'k','filled');
    hold on;
    plot(xx,yy,'r','LineWidth',2);

    xlabel(sprintf('Predictor %d',j));
    ylabel('Decoding accuracy');
    ylim([0 1]);

    title(sprintf('R^2 = %.3f, p = %.4f',R2_j,p_j));

    set(gca,'FontSize',14);
    box off;

    fprintf('\nPredictor %d\n',j);
    fprintf('Intercept:     %.5f\n',bj(1));
    fprintf('Beta:          %.5f\n',bj(2));
    fprintf('R-squared:     %.5f\n',R2_j);
    fprintf('Permutation p: %.5f\n',p_j);

end

%% stuff to save the data

%cd('C:\Users\nikic\Documents\Ganguly lab\ECoG BCI\BCI_Paper_Waves_Hand\Paper_text\Figures_New\Figure2')
cd('C:\Users\nikic\Documents\Ganguly lab\ECoG BCI\BCI_Paper_Waves_Hand\Paper_text\Figures_New_v2\Figure4')

% svg
set(gcf,'PaperPositionMode','auto');
print(gcf,'CoeffVar_InterWaveInterval_B3Hand_BCI.svg','-dsvg','-painters','-r300');
    

% png
set(gcf,'PaperPositionMode','auto');
print(gcf,'M1_speech.png','-dpng','-r500');




