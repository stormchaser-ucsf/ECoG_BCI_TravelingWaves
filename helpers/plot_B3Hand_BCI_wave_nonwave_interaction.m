function [mdl1,mdl2]=plot_B3Hand_BCI_wave_nonwave_interaction(res_days_B3)

days = size(res_days_B3,1);

x = (1:days)';

y1 = res_days_B3(:,1); % wave 
y2 = res_days_B3(:,2); % nonwave

% Colors
c1 = [0.85 0.15 0.15];   % Red: wave
c2 = [0.15 0.35 0.85];   % Blue: non-wave

figure('Color','w'); hold on;

% Thin vertical lines connecting paired observations
for i = 1:length(x)
    plot([x(i) x(i)], [y1(i) y2(i)], ...
        'Color', [0.75 0.75 0.75], ...
        'LineWidth', 0.75);
end

xx = linspace(min(x),max(x),200);

% Linear regression
%p1 = polyfit(x,y1,1);
%p2 = polyfit(x,y2,1);
%plot(xx,polyval(p1,xx),'Color',c1,'LineWidth',2);
%plot(xx,polyval(p2,xx),'Color',c2,'LineWidth',2);

mdl1 = fitlm(x,y1,'RobustOpts','off');
mdl2 = fitlm(x,y2,'RobustOpts','off');
p1 = predict(mdl1,xx');
p2 = predict(mdl2,xx');
plot(xx,p1,'Color',c1,'LineWidth',2);
plot(xx,p2,'Color',c2,'LineWidth',2);


% Individual data points
h1 = scatter(x,y1,50,c1,'filled');
h2 = scatter(x,y2,50,c2,'filled');

% Figure formatting
xlabel('Day');
ylabel('Mu-hG PAC');

legend([h1 h2],{'Wave epochs','Non-wave epochs'}, ...
    'Location','best','Box','off');

xticks(1:10);
xlim([0.5 10.5]);

set(gca,'FontSize',14,'LineWidth',1,'TickDir','out');
box off;

% Display slopes and interaction coefficient
fprintf('Wave slope: %.6f\n',p1(1));
fprintf('Non-wave slope: %.6f\n',p2(1));
fprintf('Difference in slopes: %.6f\n',p1(1)-p2(1));


