% Paper: A simulated annealing optimized watershed method for pore–grain segmentation and structural characterization from core micro-CT images代码

clc;clear all; close all;


I0 = imread('002.png');
if size(I0,3)==3
    I = rgb2gray(I0);
end
I = im2double(I);
[H,W] = size(I);

[x,y] = meshgrid(1:W,1:H);
cx = W/2; cy = H/2;
r = min(W,H)/2 * 0.925;
mask_circle = ((x-cx).^2 + (y-cy).^2) <= r^2;
I_roi = I .* mask_circle;

I_smooth = imgaussfilt(I_roi, 1.0);
I_enhance = adapthisteq(I_smooth,'ClipLimit',0.005,'NumTiles',[16,16]);

%% ========== Sauvola自适应阈值分割（重点修改部分） ==========
win = 141;    % 邻域窗口，奇数
k = 0.1;    % 关键参数！k越大，分割越严格，减少误分割
BW = sauvola(I_enhance, win, k);  

BW_solid = BW .* mask_circle;
BW_pore = ~BW .* mask_circle;


%% ========== 形态学后处理 ==========
BW_pore = bwareaopen(BW_pore, 15);   % 剔除微小噪点
se_close = strel('disk',2);
BW_pore = imclose(BW_pore, se_close);
% BW_pore = imfill(BW_pore,'holes');
BW_pore = BW_pore .* mask_circle;
BW_solid = ~BW_pore .* mask_circle;

% %% ========== 绘图 ==========
% figure('Color','w');
% subplot(2,2,1);imshow(I0);title('原始灰度图');
% subplot(2,2,2);imshow(I_enhance);title('增强平滑ROI图像');
% subplot(2,2,3);imshow(~BW_solid);title('固相区域');
% subplot(2,2,4);imshow(BW_pore);title('分割得到孔隙区域');

BW_solid_fill=imfill(BW_solid,'holes');

%% ========== 孔隙率计算 ==========
valid_pixel_num = sum(mask_circle(:));
pore_pixel_num = sum(BW_pore(:));
porosity = pore_pixel_num / valid_pixel_num;
fprintf('孔隙率 = %.4f \n', porosity);

%% ==========模拟退火优化分水岭==================================

bw_origin=BW_pore;
bw = bwareaopen(~bw_origin, 1);   %剔除小噪点
cc_ori = bwconncomp(~bw);
fprintf('原图二值连通团数量：%d\n',cc_ori.NumObjects);
figure('Color','w');
subplot(2,3,1);
imshow(BW_pore,[]);title('输入原图');

%% ===================== 模拟退火SA参数设置 =====================
T0      = 100;     %初始温度
T_end   = 0.1;     %终止温度
alpha   = 0.92;    %降温系数
x_cur   = 1.0;     %h_thresh初始值
x_min   = 0.2;
x_max   = 4.0;

cost_cur = evalCost(x_cur, bw);
x_best   = x_cur;
cost_best= cost_cur;

fprintf('\n==========模拟退火开始寻优h_thresh==========\n');
iter = 0;
T = T0;
while(T > T_end)
    iter = iter + 1;
    %邻域扰动
    dx = (rand()-0.5)*0.4;
    x_new = x_cur + dx;
    x_new = max(x_min, min(x_max, x_new));

    cost_new = evalCost(x_new, bw);
    deltaE = cost_new - cost_cur;

    %Metropolis准则
    if (deltaE < 0) || (rand() < exp(-deltaE/T))
        x_cur = x_new;
        cost_cur = cost_new;
    end

    if(cost_cur < cost_best)
        cost_best = cost_cur;
        x_best = x_cur;
    end

    T = T * alpha;
    if mod(iter,10)==0
        fprintf('iter=%d | T=%.2f | curr_h=%.3f cost=%.2f | best_h=%.3f best_cost=%.2f\n',...
            iter,T,x_cur,cost_cur,x_best,cost_best);
    end
end
fprintf('\n==========SA寻优完成==========\n');
h_opt = x_best;
fprintf('SA最优h_thresh = %.3f\n',h_opt);
h_opt=2;
%% ===================== 使用SA最优参数执行距离?种子洪水分割 =====================
D = bwdist(~bw);
subplot(2,3,2);
imshow(D,[]);title('距离变换图');

D_neg = -D;
seed_mask = imhmin(D_neg, h_opt);
seeds = bwconncomp(~seed_mask);
label_seed = labelmatrix(seeds);
subplot(2,3,3);
imshow(label_seed,[]);title(['种子标记图，h_{opt}=',num2str(h_opt,'%.2f')]);
fprintf('SA最优参数下种子数量：%d\n',seeds.NumObjects);

D_imposed = imimposemin(D_neg, seed_mask);
L = watershed(D_imposed);
L(~bw) = 0;

subplot(2,3,4);
imshow(label2rgb(L));title('SA?优化分割结果');

%% ==========提取分水岭脊线（颗粒之间分割线） ==========

ridge_line = (L == 0) & bw;
subplot(2,3,5);
imshow(~ridge_line);title('分水岭脊线掩码');

%% ==========颗粒统计与质心标记 ==========
stats = regionprops(~L,'Area','Centroid');
numObj = length(stats);
fprintf('分割得到颗粒数量：%d\n',numObj);

subplot(2,3,6);
imshow(~bw); hold on;
for i = 1:numObj
    c = stats(i).Centroid;
    plot(c(1),c(2),'r+','MarkerSize',4);
end
title('颗粒质心标记');hold off;

%% ===================== 分水岭脊线提取绘制【修复rgb类型bug】 =====================
D = bwdist(~bw);

max_mask = imextendedmax(D, 0.9);
figure,subplot(2,3,1);imshow(max_mask);title('局部极大值种子点');

markers = bwlabel(max_mask);
markers(~bw) = 0;

D = bwdist(~bw);
D_inv = -D;
L = watershed(imimposemin(D_inv, markers));

ridge_line = (L == 0);
subplot(2,3,2);imshow(ridge_line);title('分水岭脊线');

overlay = bw;
overlay(ridge_line) =0;
subplot(2,3,3);imshow(overlay);title('脊线叠加原图');
overlay=1-overlay;
subplot(2,3,4);imshow(overlay);title('脊线叠加原图');

Eesult=overlay.*BW_solid_fill;
subplot(2,3,5);imshow(Eesult);title('分割结果');

imwrite(overlay, 'BINARY_jx.png');

% 核心：删除像素面积小于阈值的离散白点，阈值按需修改
bw = imbinarize(Eesult);
bw_clean = bwareaopen(bw, 20);  

figure
subplot(121),imshow(bw),title('原图（含离散小白点）')
subplot(122),imshow(Eesult),title('去除离散小白点后')


figure,imshow(ridge_line.*BW_solid_fill);



I = BW_pore;  
if size(I,3)==3
    I = rgb2gray(I);
end
BW = imbinarize(I);  
[L, num_pore] = bwlabel(BW);  
stats = regionprops(L, 'Area','Centroid');
pore_areas = [stats.Area];  

% %% 输出结果（变量名改用英文，解决报错）
% fprintf('一共检测到 %d 个独立孔隙\n', num_pore);
% idx = (1:num_pore)';
% T = table(idx, pore_areas', 'VariableNames',{'PoreID','PixelArea'});
% disp(T);

% 总孔隙面积 & 孔隙率
total_area = sum(pore_areas);
img_total_pixels = numel(BW);
porosity = total_area / img_total_pixels;
fprintf('总孔隙像素面积：%d\n图像总像素：%d\n孔隙率：%.4f\n',...
    total_area, img_total_pixels, porosity);





%%=========================计算分选系数===========================================
I = BW_pore;  

% 转灰度
if size(I,3)==3
    I = rgb2gray(I);
end
BW = imbinarize(I);  
[L, num_pore] = bwlabel(BW);  
stats = regionprops(L, 'Area','Centroid');
pore_areas = [stats.Area];  

%% ========== 剔除图像边界截断孔隙（推荐开启）==========
edge_remove = true;
if edge_remove
    [H, W] = size(L);
    edge_mask = false(H,W);
    edge_mask(1,:)=true; edge_mask(H,:)=true;
    edge_mask(:,1)=true; edge_mask(:,W)=true;
    
    edge_ids = unique(L(edge_mask));
    edge_ids(edge_ids==0) = [];
    keep_idx = ~ismember(1:num_pore, edge_ids);
    
    % 过滤后的孔隙面积数组
    pore_areas = pore_areas(keep_idx);
    num_pore = length(pore_areas);
end
%% ===================================================

%% 1. 输出孔隙基础信息
fprintf('有效独立孔隙总数 = %d\n', num_pore);
idx = (1:num_pore)';
T_area = table(idx, pore_areas', 'VariableNames',{'PoreID','PixelArea'});

% 总孔隙面积、孔隙率
total_pore_area = sum(pore_areas);
img_total_pixels = numel(BW);
porosity = total_pore_area / img_total_pixels;
fprintf('总孔隙像素面积：%d\n图像总像素：%d\n孔隙率：%.4f\n',...
    total_pore_area, img_total_pixels, porosity);

%% 2. 由孔隙面积计算【等效圆直径】(像素单位)
pixelScale = 4.1126;   %μm/像素 CT体素分辨率

%% 2. 由孔隙面积计算【等效圆直径】
D_eq_pixel = sqrt(4 .* pore_areas / pi);   %像素单位
D_eq_um = D_eq_pixel * pixelScale;         %转为真实μm

%% ----计算平均孔直径----
meanD_um = mean(D_eq_um);                  %算术平均孔直径 μm
D50_um   = median(D_eq_um);                %中值孔径 D50 μm
meanD_area_um = sum(D_eq_um .* pore_areas)/sum(pore_areas); %面积加权平均孔径 μm

fprintf('\n=====孔隙孔径统计=====\n');
fprintf('算术平均孔直径 = %.4f μm\n', meanD_um);
fprintf('中值孔径 D50   = %.4f μm\n', D50_um);
fprintf('面积加权平均孔径 = %.4f μm\n', meanD_area_um);

%% ===================== 孔径分级统计（对应你的表格） =====================
edges = [0,20,40,60,80,100,120,140,160,180,200,...
         220,240,260,280,300,320,340,360,380,400,inf];
bin_name = {
    '<20','20~40','40~60','60~80','80~100','100~120','120~140','140~160',...
    '160~180','180~200','200~220','220~240','240~260','260~280','280~300',...
    '300~320','320~340','340~360','360~380','380~400','>400'};

% 1）区间孔隙数目
count_bin = histcounts(D_eq_um, edges);
N_total = length(D_eq_um);
num_freq_bin = count_bin / N_total * 100;   %数目频率 %

% 2）区间孔隙面积求和、面积频率
area_bin = zeros(size(count_bin));
for ib = 1:length(bin_name)
    ind = (D_eq_um >= edges(ib)) & (D_eq_um < edges(ib+1));
    area_bin(ib) = sum(pore_areas(ind));
end
A_total = sum(pore_areas);
area_freq_bin = area_bin / A_total *100;    %面积频率 %

% fprintf('\n========== Pore size classification statistics ==========\n');
% fprintf('Class\tEquivalent diameter bin (μm)\tPore count\tNumber frequency(%%)\tArea frequency(%%)\n');
% for ib = 1:length(bin_name)
%     fprintf('%d\t%s\t\t%d\t\t%.2f\t\t%.2f\n',...
%         ib, bin_name{ib}, count_bin(ib), num_freq_bin(ib), area_freq_bin(ib));
% end

% T_bin = table(...
%     (1:length(bin_name))', ...
%     bin_name', ...
%     count_bin', ...
%     num_freq_bin', ...
%     area_freq_bin',...
%     'VariableNames',{'Class','EquivalentDiameterBin_um','PoreCount','NumberFrequency_pct','AreaFrequency_pct'});
% 
% writetable(T_bin,'Pore_size_classification_statistics.xlsx');
% disp(T_bin);

%% 绘制孔径分布直方图（数目频率）
figure('Color','w');

bar(1:length(bin_name),num_freq_bin);
set(gca,'XTick',1:2:length(bin_name),'XTickLabel',bin_name(1:2:end));
xlabel('Equivalent pore diameter bin / μm');ylabel('Number frequency / %');%title('孔隙数目分布');
xtickangle(45);

figure('Color','w');
bar(1:length(bin_name),area_freq_bin);
set(gca,'XTick',1:2:length(bin_name),'XTickLabel',bin_name(1:2:end));
xlabel('Equivalent pore diameter bin / μm');ylabel('Area frequency / %');%title('孔隙面积分布');
xtickangle(45);
Phi = -log2(D_eq_um);


area_cum_freq = cumsum(area_freq_bin);

figure('Color','w','Position',[80,80,1100,600]);
hold on;

x_pos = 1:length(bin_name);

%1.面积频率 灰色填充柱
b = bar(x_pos, area_freq_bin,0.8);
b.FaceColor = [0.65 0.65 0.65];
b.EdgeColor = 'black';

%2.孔径数目频率 虚线
plot(x_pos, num_freq_bin,'k--','LineWidth',1.4,'DisplayName','孔径频率');

%3.面积累积频率 实线
plot(x_pos, area_cum_freq,'k-','LineWidth',1.6,'DisplayName','面积累积频率');

hold off;

xlabel('孔直径($\mu \mathrm{m}$)','Interpreter','latex','FontSize',12);
ylabel('频率($\%$)','Interpreter','latex','FontSize',12);
title('孔隙统计直方图','FontSize',16);

xticks(1:2:length(bin_name));
xticklabels(bin_name(1:2:end));
xtickangle(35);

ylim([0,110]);
yticks(0:20:100);

legend({'面积频率','孔径频率','面积累积频率'},'Location','northwest','Box','off');
grid off;
set(gca,'FontName','SimSun');
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

D_eq=D_eq_um;
%% 3. Φ粒度转换 Φ = -log2(D)
Phi = -log2(D_eq);  

if num_pore < 8
    error('有效孔隙数量太少，不足以计算百分位与分选系数！');
end

%% 4. 排序求取粒度百分位数
Phi_sort = sort(Phi);
n = length(Phi_sort);

p5  = round(0.05*n);
p16 = round(0.16*n);
p50 = round(0.50*n);
p84 = round(0.84*n);
p95 = round(0.95*n);

Phi5  = Phi_sort(p5);
Phi16 = Phi_sort(p16);
Phi50 = Phi_sort(p50);
Phi84 = Phi_sort(p84);
Phi95 = Phi_sort(p95);

%% 5. Folk-Ward 粒度参数
Mz  = (Phi16 + Phi50 + Phi84)/3;                     % 平均粒径(Φ)
Sd  = (Phi84 - Phi16)/4 + (Phi95 - Phi5)/6.6;        % 分选系数
Sk  = ((Phi84+Phi16-2*Phi50)/(2*(Phi84-Phi16))) + ((Phi95+Phi5-2*Phi50)/(2*(Phi95-Phi5))); %偏态

%% 打印粒度结果
fprintf('\n===== Folk-Ward孔隙粒度参数 =====\n');
fprintf('Φ5=%.3f  Φ16=%.3f  Φ50=%.3f  Φ84=%.3f  Φ95=%.3f\n',Phi5,Phi16,Phi50,Phi84,Phi95);
fprintf('平均孔隙粒径 Mz(Φ) = %.3f\n',Mz);
fprintf('分选系数 Sd        = %.3f\n',Sd);
fprintf('粒度偏态 Sk        = %.3f\n',Sk);

%% 分选等级判定
if     Sd < 0.35; grade = '极好分选';
elseif Sd < 0.50; grade = '好分选';
elseif Sd < 0.71; grade = '中等分选';
elseif Sd < 1.00; grade = '较差分选';
elseif Sd < 2.00; grade = '差分选';
else; grade = '极差分选';
end
fprintf('孔隙分选等级：%s\n',grade);

%% ===================== Trask分选系数 S0 =====================
r_um = D_eq_um ;   % 等效孔隙半径 μm
[pore_r_sort, idx_sort] = sort(r_um);
area_sort = pore_areas(idx_sort);

cum_area = cumsum(area_sort);
cum_area_norm = cum_area / sum(area_sort);  % 归一化累积面积 0~1

r25 = interp1(cum_area_norm, pore_r_sort, 0.25, 'linear','extrap');
r75 = interp1(cum_area_norm, pore_r_sort, 0.75, 'linear','extrap');

S0_trask = sqrt(r75 / r25);

fprintf('\n===== Trask分选系数 S0 =====\n');
fprintf('r25 = %.3f μm  , r75 = %.3f μm\n',r25,r75);
fprintf('Trask分选系数 S0 = %.3f\n',S0_trask);

% Trask分选等级判定
if     S0_trask < 1.25; trask_grade = '分选好';
elseif S0_trask < 2.00; trask_grade = '分选中等';
elseif S0_trask < 4.00; trask_grade = '分选差';
else; trask_grade = '分选极差';
end
fprintf('Trask分选等级：%s\n',trask_grade);




%% ========== 可视化 ==========
figure('Color','w');
subplot(2,2,1);
imshow(BW); title('二值孔隙图像(白色=孔隙)');

subplot(2,2,2);
imshow(label2rgb(L,'jet','k','shuffle')); title('孔隙分区着色');
hold on;
stats_all = regionprops(L,'Centroid');
for i = 1:length(stats_all)
    cen = stats_all(i).Centroid;
    text(cen(1),cen(2),num2str(i),'Color','w','FontSize',7);
end
hold off;

subplot(2,2,3);
hist(D_eq,25);
xlabel('Equivalent Diameter D_{eq}(pixel)');ylabel('Number of Pores');%title('Distribution of pore equivalent diameter');

subplot(2,2,4);
hist(Phi_sort,25);
xlabel('\Phi粒径');ylabel('孔隙数量');title('\Phi粒度分布直方图');
%%=======================计算平均配位数===========================================
I=Eesult;
if size(I,3)==3
    I = rgb2gray(I);
end
BW = imbinarize(I);  


BW = imbinarize(I);
particle_mask = ~BW;   % particle_mask=1 → 黑色颗粒
[L_particle, N_particle] = bwlabel(particle_mask);
stats_p = regionprops(L_particle,'Centroid','Area');
white_skel_all = bwmorph(BW,'skeleton',Inf);
skel_clean = bwareaopen(white_skel_all,30);  
[y_sk, x_sk] = find(skel_clean);
neigh8 = [-1 -1;-1 0;-1 1;
           0 -1;     0 1;
           1 -1; 1 0;1 1];
particle_pairs = [];

for k = 1:length(x_sk)
    x0 = x_sk(k);
    y0 = y_sk(k);
    lab_list = [];
    for n = 1:8
        xx = x0 + neigh8(n,1);
        yy = y0 + neigh8(n,2);
        if xx>=1 && yy>=1 && xx<=size(L_particle,2) && yy<=size(L_particle,1)
            lid = L_particle(yy,xx);
            if lid > 0
                lab_list = [lab_list, lid];
            end
        end
    end
    lab_list = unique(lab_list);
    if length(lab_list)>=2
        pair = sort([lab_list(1), lab_list(2)]);
        particle_pairs = [particle_pairs; pair];
    end
end

% 去重配对
if ~isempty(particle_pairs)
    particle_pairs = unique(particle_pairs,'rows');
end

% ========== 5. 统计配位数 ==========
CN = zeros(N_particle,1);
if ~isempty(particle_pairs)
    for pid = 1:N_particle
        cnt = sum(particle_pairs(:,1)==pid) + sum(particle_pairs(:,2)==pid);
        CN(pid) = cnt;
    end
else
    disp('警告：分割白线两侧未识别到颗粒配对！');
end

% ========== 6. 结果输出 ==========
avg_CN_all = mean(CN);
CN_valid = CN(CN>0);
if ~isempty(CN_valid)
    avg_CN_valid = mean(CN_valid);
else
    avg_CN_valid = 0;
end


%% ========== 颗粒圆形度计算 ==========
fprintf('\n========== 颗粒磨圆度（圆形度）统计 ==========\n');
stats_particle = regionprops(L_particle,'Area','Perimeter','Centroid','MajorAxisLength','MinorAxisLength');
N_particle = length(stats_particle);

Circularity = zeros(N_particle,1);
EquivD_particle = zeros(N_particle,1);
for i = 1:N_particle
    A = stats_particle(i).Area;
    P = stats_particle(i).Perimeter;
    Circularity(i) = (4*pi*A)/(P^2);    % 圆形度 0~1
    EquivD_particle(i) = sqrt(4*A/pi);  % 颗粒等效直径
end

[H,W] = size(L_particle);
edgeThick = 5;
is_edge_particle = false(N_particle,1);
for i = 1:N_particle
    xc = stats_particle(i).Centroid(1);
    yc = stats_particle(i).Centroid(2);
    if xc < edgeThick || xc > W-edgeThick || yc < edgeThick || yc > H-edgeThick
        is_edge_particle(i)=true;
    end
end

valid_Circ = Circularity(~is_edge_particle);
if ~isempty(valid_Circ)
    avg_Circ = mean(valid_Circ);
    fprintf('有效颗粒数量：%d，平均圆形度(磨圆度) = %.4f\n',length(valid_Circ),avg_Circ);
end

% 输出表格（变量名英文，无中文，避免table报错）
particleID = (1:N_particle)';
T_particle = table(particleID,EquivD_particle,Circularity,is_edge_particle,...
    'VariableNames',{'ParticleID','EquivalentDiameter','Circularity','IsEdgeParticle'});
disp(T_particle);
% writetable(T_particle,'Particle_Morphology.xlsx');

%% ========== 绘图：颗粒图，标注圆形度 ==========
figure('Color','w');
rgb_particle = label2rgb(L_particle,'jet','k','shuffle');
imshow(rgb_particle);
title('颗粒分区图，数字=圆形度 Circularity');
hold on;
for i = 1:N_particle
    c = stats_particle(i).Centroid;
    text(c(1),c(2),sprintf('%.2f',Circularity(i)),'Color','w','FontSize',7);
end
hold off;

%% ========== 圆形度分布直方图 ==========
figure('Color','w');
histogram(valid_Circ,'BinWidth',0.05,'FaceColor',[0.15,0.55,0.75],'EdgeColor','k');
xlabel('Circularity','FontName','Times New Roman');
ylabel('Number of particles','FontName','Times New Roman');
title('Distribution of particle circularity','FontName','Times New Roman');
grid on;
set(gca,'FontName','Times New Roman');

%% ========== 颗粒等效直径计算 ==========
fprintf('\n========== 颗粒等效直径统计 ==========\n');
stats_particle = regionprops(L_particle,'Area','Perimeter','Centroid');
N_particle = length(stats_particle);

Particle_Area = zeros(N_particle,1);
Particle_EquivD = zeros(N_particle,1);
Circularity = zeros(N_particle,1);

for i = 1:N_particle
    A = stats_particle(i).Area;
    P = stats_particle(i).Perimeter;
    Particle_Area(i) = A;
    Particle_EquivD(i) = sqrt(4*A/pi);  % 等效直径，像素单位
    Circularity(i) = (4*pi*A)/(P^2);    % 圆形度（磨圆度）
end
[H,W] = size(L_particle);
edgeThick = 5;
is_edge_particle = false(N_particle,1);
for i = 1:N_particle
    xc = stats_particle(i).Centroid(1);
    yc = stats_particle(i).Centroid(2);
    if xc < edgeThick || xc > W-edgeThick || yc < edgeThick || yc > H-edgeThick
        is_edge_particle(i)=true;
    end
end

valid_EquivD = Particle_EquivD(~is_edge_particle);

%% ========= CT体素分辨率参数 =========
pixelScale = 4.1126;   %μm/像素 CT体素分辨率
Particle_EquivD_um = Particle_EquivD * pixelScale;    %全部颗粒等效直径，μm
valid_EquivD_um = valid_EquivD * pixelScale;          %有效颗粒等效直径，μm

if ~isempty(valid_EquivD)
    avg_EquivD = mean(valid_EquivD);
    avg_EquivD_um = mean(valid_EquivD_um);
    fprintf('有效颗粒数量：%d\n',length(valid_EquivD));
    fprintf('平均颗粒等效直径(像素) = %.4f\n',avg_EquivD);
    fprintf('平均颗粒等效直径(μm) = %.4f\n',avg_EquivD_um);
end

fprintf('\n像素物理分辨率：%.4f μm/px\n',pixelScale);
fprintf('颗粒等效直径（像素）→ 微米转换完成\n');


%% ========== 颗粒等效直径分布直方图 ==========
figure('Color','w');
histogram(valid_EquivD,'BinWidth',5,'FaceColor',[0.2,0.6,0.8],'EdgeColor','k');
xlabel('Particle equivalent diameter (pixel)','FontName','Times New Roman');
ylabel('Number of particles','FontName','Times New Roman');
title('Distribution of particle equivalent diameter','FontName','Times New Roman');
grid on;
set(gca,'FontName','Times New Roman');


%% ========== Wadell 标准磨圆度 Roundness 计算 ==========
pixelScale = 4.1126;
stats_particle = regionprops(L_particle,'Area','Perimeter','Centroid');
N_particle = length(stats_particle);

WadellRoundness = zeros(N_particle,1);
Circularity = zeros(N_particle,1);
Particle_EquivD_um = zeros(N_particle,1);

curv_threshold = 0.005;  

for i = 1:N_particle
    A = stats_particle(i).Area;
    P = stats_particle(i).Perimeter;
    % 圆形度
    Circularity(i) = (4*pi*A)/(P^2);
    EquivD_px = sqrt(4*A/pi);
    Particle_EquivD_um(i) = EquivD_px * pixelScale;
    
    % 1.提取颗粒外轮廓
    B = bwboundaries(L_particle == i,'noholes');
    if isempty(B)
        WadellRoundness(i)=NaN;
        continue;
    end
    boundary = B{1};
    x = boundary(:,2);
    y = boundary(:,1);
    
    win = 7; %平滑窗口，奇数；轮廓粗糙就调大
    x = movmean(x,win);
    y = movmean(y,win);
    % 去除重复点
    dx_diff = diff(x);
    dy_diff = diff(y);
    idx_keep = [true; (abs(dx_diff)+abs(dy_diff))>0.5];
    x = x(idx_keep);
    y = y(idx_keep);
    if length(x)<10
        WadellRoundness(i)=NaN;
        continue;
    end
    
    % 3.轮廓逐点曲率计算
    dx = gradient(x);
    dy = gradient(y);
    d2x = gradient(dx);
    d2y = gradient(dy);
    % 平面曲率公式
    k = (dx.*d2y - dy.*d2x)./((dx.^2 + dy.^2).^(3/2));
    k(isnan(k)|isinf(k)) = 0;
    
    % 4.识别棱角：曲率绝对值大于阈值，正曲率为外凸棱角
    corner_idx = find(k > curv_threshold);
    if isempty(corner_idx)
        WadellRoundness(i)=1; %无棱角，磨圆度=1
        continue;
    end
    
    % 棱角曲率半径 r = 1/k
    r_corner = 1./k(corner_idx);
    r_corner(r_corner<0)=[];
    if isempty(r_corner)
        WadellRoundness(i)=1;
        continue;
    end
    
    % 5.求颗粒最大内切圆半径 R_ins（距离变换）
    mask = L_particle == i;
    D_trans = bwdist(~mask);
    R_ins = max(D_trans(:)); %单位：像素
    
    % Wadell磨圆度
        % Wadell磨圆度
    r_mean = mean(r_corner);
    WadellRoundness(i) = r_mean / R_ins;
    
    % 限制取值在0~1，防止异常值（替代clamp）
    WadellRoundness(i) = max( min(WadellRoundness(i), 1), 0 );
end

%% 剔除边缘颗粒，和前面保持一致
[H,W] = size(L_particle);
edgeThick = 5;
is_edge_particle = false(N_particle,1);
for i = 1:N_particle
    xc = stats_particle(i).Centroid(1);
    yc = stats_particle(i).Centroid(2);
    if xc < edgeThick || xc > W-edgeThick || yc < edgeThick || yc > H-edgeThick
        is_edge_particle(i)=true;
    end
end

valid_Round = WadellRoundness(~is_edge_particle);
valid_Circ = Circularity(~is_edge_particle);
if ~isempty(valid_Round)
    avg_Round = mean(valid_Round,'omitnan');
    avg_Circ = mean(valid_Circ,'omitnan');
    fprintf('\n========== Wadell磨圆度统计 ==========\n');
    fprintf('有效颗粒数量 = %d\n',length(valid_Round));
    fprintf('平均Wadell Roundness = %.4f\n',avg_Round);
    fprintf('平均Circularity圆形度 = %.4f\n',avg_Circ);
end


%% Wadell磨圆度分布直方图
figure('Color','w');
histogram(valid_Round,'BinWidth',0.05,'FaceColor',[0.15,0.55,0.75],'EdgeColor','k');
xlabel('Wadell roundness','FontName','Times New Roman');
ylabel('Number of particles','FontName','Times New Roman');
title('Distribution of particle Wadell roundness','FontName','Times New Roman');
grid on;
set(gca,'FontName','Times New Roman');

%% 颗粒图上标注Wadell磨圆度
figure('Color','w');
rgb_particle = label2rgb(L_particle,'jet','k','shuffle');
imshow(rgb_particle);
title('Particle map, number = Wadell roundness');
hold on;
for i = 1:N_particle
    if ~is_edge_particle(i) && ~isnan(WadellRoundness(i))
        c = stats_particle(i).Centroid;
        text(c(1),c(2),sprintf('%.2f',WadellRoundness(i)),'Color','w','FontSize',7);
    end
end
hold off;


%% ===================== 代价函数：输入h_thresh，返回cost，cost越小分割效果越好 =====================
function cost = evalCost(h, bw)
    D = bwdist(~bw);
    D_neg = -D;
    seed_mask = imhmin(D_neg, h);
    seeds_cc = bwconncomp(seed_mask);
    nSeed = seeds_cc.NumObjects;

    D_imposed = imimposemin(D_neg, seed_mask);
    L = watershed(D_imposed);
    L(~bw) = 0;

    stats = regionprops(L,'Area');
    nObj = length(stats);
    ridge = (L==0)&bw;
    ridgeLen = sum(ridge(:));

    %欠分割严重：只有1个颗粒，给予巨大代价
    if nObj <= 1
        cost = 1e6;
        return;
    end
    %种子数与分割颗粒数偏差 + 脊线长度惩罚(抑制过分割)
    dev = abs(nSeed - nObj);
    cost = dev * 20 + ridgeLen * 0.01;
end


%% Sauvola函数放在脚本末尾
function BW = sauvola(I, win, k, R)
if nargin<4,R=0.5;end
if nargin<3,k=0.3;end
if nargin<2,win=31;end
I = im2double(I);
m = imboxfilt(I,win);          % 局部均值
sigma = stdfilt(I,ones(win));  % 局部标准差
T = m .* (1 + k.*(sigma/R - 1));
BW = I > T;   % I > T → 亮区域=固相
end