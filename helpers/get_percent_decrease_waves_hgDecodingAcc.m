
function [change per_change] = get_percent_decrease_waves_hgDecodingAcc


change=NaN(10,3);
per_change = [];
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

change(:,1) = diff(res')';
per_change(:,1) = (res(:,2)-res(:,1) )./res(:,1);


%b3
clearvars -except res_B3 res_B1 res_bin_B1 change per_change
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

change(:,2) = diff(res')';
per_change(:,2) = (res(:,2)-res(:,1) )./res(:,1);

%b6
clearvars -except res_B3 res_B1 res_bin_B3 res_bin_B1 change per_change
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

change(:,3) = diff(res')';
per_change(:,3) = (res(:,2)-res(:,1) )./res(:,1);

