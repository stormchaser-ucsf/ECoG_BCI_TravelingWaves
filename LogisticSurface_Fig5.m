%% Robust fractional logistic regression
% x1, x2: predictors
% y: accuracy bounded between 0 and 1

cd('/media/user/Data/ecog_data/ECoG BCI/GangulyServer/Multistate B3')

%load mu_power_waves_vs_nonwaves_B3_Hand
load mu_power_waves_B3_Hand
x1 = mu_power_waves_B3_Hand;
%load mu_pac_waves_vs_nonwaves_B3_Hand
load mu_pac_waves_B3_Hand
x2 = mu_pac_waves_B3_Hand;

% 
% load mu_power_nonwaves_B3_Hand
% x1 = mu_power_nonwaves_B3_Hand;
% load mu_pac_nonwaves_B3_Hand
% x2 = mu_pac_nonwaves_B3_Hand;


load B3_CL_HandAccDays
y = acc/100;


x1 = double(x1(:));
x2 = double(x2(:));
y = double(y(:));

n = length(y);

%% Regression options

method = 'standard';    % 'standard', 'huber', 'bisquare'

nIter = 10000;

% Fixed scale for robust deviance residuals
robustScale = 0.25;

% Standardize predictors for numerical stability
X = [x1 x2];

mu = mean(X,1);
sigma = std(X,0,1);
sigma(sigma == 0) = 1;

Xz = (X-mu)./sigma;

% Design matrix
A = [ones(n,1) Xz];

% Sigmoid function
sig = @(z) 1./(1+exp(-z));

% Numerically stable log loss
loss = @(b,A,y) mean(max(A*b,0) - y.*(A*b) ...
                    + log1p(exp(-abs(A*b))));

opts = optimset('Display','off', ...
                'MaxIter',5000, ...
                'MaxFunEvals',10000, ...
                'TolX',1e-8, ...
                'TolFun',1e-8);

%% Fit logistic regression

b = fitRobustLogistic(A,y,method,robustScale,opts);

% Predicted accuracy
ypred = sig(A*b);

% Observed log loss
LL_real = loss(b,A,y);

% Intercept-only model
p0 = min(max(mean(y),eps),1-eps);

LL_null = -mean(y.*log(p0) + (1-y).*log(1-p0));

% Log-loss pseudo R-squared
R2_pseudo = 1 - LL_real/LL_null;

% Conventional R-squared
R2 = 1 - sum((y-ypred).^2)/sum((y-mean(y)).^2);

% MSE
MSE = mean((y-ypred).^2);

% Convert coefficients back to original predictor units
beta = zeros(3,1);
beta(2:3) = b(2:3)./sigma';
beta(1) = b(1) - mu*beta(2:3);

%% Plot logistic regression surface

[X1,X2] = meshgrid(linspace(min(x1),max(x1),100), ...
                   linspace(min(x2),max(x2),100));

Y = sig(beta(1) + beta(2)*X1 + beta(3)*X2);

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

title(sprintf('%s logistic regression: R^2 = %.3f', ...
              method,R2));

%% Permutation test

rng(42);

LL_shuffle = zeros(nIter,1);
R2_shuffle = zeros(nIter,1);

% Generate permutations for reproducibility
permIdx = zeros(n,nIter);

for i = 1:nIter
    permIdx(:,i) = randperm(n)';
end

parfor i = 1:nIter

    % Shuffle dependent variable
    ys = y(permIdx(:,i));

    % Refit using the same regression method
    bs = fitRobustLogistic(A,ys,method,robustScale,opts);

    % Predicted accuracy
    yhat = sig(A*bs);

    % Log loss
    LL_shuffle(i) = loss(bs,A,ys);

    % Conventional R-squared
    R2_shuffle(i) = 1 - ...
        sum((ys-yhat).^2)/sum((ys-mean(ys)).^2);

end

% Permutation significance based on log loss
pval = (1 + sum(LL_shuffle <= LL_real))/(nIter+1);

% Permutation significance based on R-squared
pval_R2 = (1 + sum(R2_shuffle >= R2))/(nIter+1);

%% Plot log-loss null distribution

figure;
histogram(LL_shuffle,30, ...
    'FaceColor',[0.6 0.6 0.6], ...
    'EdgeColor','none');

hold on;

xline(LL_real,'r','LineWidth',3);
xline(LL_null,'k--','LineWidth',2);

xlabel('Log loss');
ylabel('Permutation count');

legend('Shuffled','Observed','Intercept-only');

title(sprintf('Permutation test: p = %.4f',pval));

set(gca,'FontSize',14);
box off;

%% Plot R-squared null distribution

figure;
histogram(R2_shuffle,30, ...
    'FaceColor',[0.6 0.6 0.6], ...
    'EdgeColor','none');

hold on;
xline(R2,'r','LineWidth',3);

xlabel('R^2');
ylabel('Permutation count');

title(sprintf('Permutation test: p = %.4f',pval_R2));

set(gca,'FontSize',14);
box off;

%% Obtain robust regression weights

[~,weights] = robustLogisticLoss( ...
    b,A,y,method,robustScale);

figure;
bar(weights,'FaceColor',[0.3 0.3 0.3]);

xlabel('Observation');
ylabel('Robust regression weight');

ylim([0 1.1]);
xticks(1:n);

set(gca,'FontSize',14);
box off;

title(sprintf('%s regression weights',method));

%% Display results

fprintf('\nRegression method: %s\n',method);
fprintf('Intercept:          %.5f\n',beta(1));
fprintf('Beta 1:             %.5f\n',beta(2));
fprintf('Beta 2:             %.5f\n',beta(3));
fprintf('Real log loss:      %.5f\n',LL_real);
fprintf('Null log loss:      %.5f\n',LL_null);
fprintf('MSE:                %.5f\n',MSE);
fprintf('Pseudo R-squared:   %.5f\n',R2_pseudo);
fprintf('R-squared:          %.5f\n',R2);
fprintf('Log-loss p-value:   %.5f\n',pval);
fprintf('R-squared p-value:  %.5f\n',pval_R2);


%% Local functions
% Keep these at the end of the script

function b = fitRobustLogistic(A,y,method,s,opts)

    % Initialize with intercept-only model
    p0 = min(max(mean(y),eps),1-eps);

    b0 = zeros(size(A,2),1);
    b0(1) = log(p0/(1-p0));

    % Standard logistic regression solution
    bstd = fminsearch(@(b) ...
        robustLogisticLoss(b,A,y,'standard',s), ...
        b0,opts);

    if strcmp(method,'standard')

        b = bstd;

    else

        % Robust fit initialized from standard solution
        objective = @(b) ...
            robustLogisticLoss(b,A,y,method,s);

        [b1,f1] = fminsearch(objective,bstd,opts);

        % Alternative initialization
        [b2,f2] = fminsearch(objective,b0,opts);

        % Retain better solution
        if f1 <= f2
            b = b1;
        else
            b = b2;
        end

    end

end


function [L,w] = robustLogisticLoss(b,A,y,method,s)

    z = A*b;

    % Cross-entropy for each observation
    CE = max(z,0) - y.*z + log1p(exp(-abs(z)));

    % Entropy of observed fractional targets
    H = -(y.*log(max(y,realmin)) + ...
         (1-y).*log(max(1-y,realmin)));

    % Absolute standardized deviance residuals
    u = sqrt(2*max(CE-H,0))/s;

    switch method

        case 'standard'

            L = mean(CE);
            w = ones(size(y));

        case 'huber'

            c = 1.345;

            rho = 0.5*min(u,c).^2 + ...
                  c*max(u-c,0);

            w = min(1,c./max(u,eps));

            L = mean(rho);

        case 'bisquare'

            c = 4.685;

            q = min((u/c).^2,1);

            rho = (c^2/6)*(1-(1-q).^3);

            w = (1-q).^2;

            L = mean(rho);

        otherwise

            error('Unknown regression method');

    end

end