function filename = run_preprocess_code_B3(zthresh,session_data,working_dir,root_path,d2,ecog_grid,...
    grid_layout,elecmatrix,bpFilt,d1)

hilbert_flag=1;
xol_days=[];
xcl_days=[];
stats_ol_days={};
stats_cl_days={};
stats_ol_hg_days={};
stats_cl_hg_days={};
wave_plv_ol_days={};
nonwave_plv_ol_days={};
wave_plv_cl_days={};
nonwave_plv_cl_days={};
len_days = min(11,length(session_data));

if zthresh==0.5
    filename = 'B3_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_pt5_new.mat';
elseif zthresh==1
    filename = 'B3_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_1_new.mat';
elseif zthresh==0
    filename = 'B3_waves_Arrow_stability_hgFilterBank_PLV_AccStatsCL_v2_WaveZThresh_0_new.mat';
end

filename = fullfile(working_dir,filename)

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
    stats_ol=[];stats_ol_hg=[];
    stats_ol_days{days}=stats_ol;
    stats_ol_hg_days{days} = stats_ol_hg;

    %%%%%% get online data files %%%%%
    folders = session_data(days).folders(online_idx);
    day_date = session_data(days).Day;
    files=[];
    for ii=1:length(folders)
        %folderpath = fullfile(root_path, day_date,'HandOnline',folders{ii},'BCI_Fixed');
        folderpath = fullfile(root_path, day_date,'Robot3DArrow',folders{ii},'BCI_Fixed');
        %cd(folderpath)
        files = [files;findfiles('mat',folderpath)'];
    end

    idx=1:length(files);
    [stats_cl,stats_cl_hg] = planar_waves_stats(files(idx),d2,hilbert_flag,ecog_grid,...
        grid_layout,elecmatrix,bpFilt,d1,1,zthresh);
    stats_cl_days{days}=stats_cl;
    stats_cl_hg_days{days}=stats_cl_hg;

    save(filename,'-v7.3')

end
