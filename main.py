import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

class CNN(nn.Module):
    # num_classesは__init__内でしか使わないため、self.num_classes = num_classesは不要
    def __init__(self, num_classes=10):
        # 親を引き継ぐ
        super(CNN, self).__init__()

        # .Sequential → 複数の層をまとめて一塊として扱うためのコンテナ
        #
        # 事前に以下のように設定しとくと
        # def forward(self, x):
        #     x = self.features(x)  # 上と全く同じ処理
        #     return x
        #
        # 以下のように内部で順番に実行してくれる
        # def forward(self, x):
        #     x = self.conv1(x)
        #     x = self.bn1(x)
        #     x = self.relu1(x)
        #     x = self.pool1(x)
        #     x = self.conv2(x)
        #     x = self.bn2(x)
        #     x = self.relu2(x)
        #     x = self.pool2(x)
        #     return x
        self.features = nn.Sequential(
            # ブロック1: 3ch → 32ch, 32x32 → 16x16
            # nn.Conv2d(
            #   in_channels=3,      # 入力チャネル数（RGB画像なら3）
            #   out_channels=32,    # 出力チャネル数（フィルター数）
            #   kernel_size=3,      # フィルターサイズ（3x3）
            #   padding=1,          # 出力サイズを保つためのゼロ埋め
            #   bias=False          # バイアス項（切片）を使わない設定
            # )
            # フィルター（カーネル）を画像全体にスライドさせながら特徴マップを作る
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            # nn.BatchNorm2d(num_features=32)  # out_channelsと同じ値を指定
            # 各チャネルの値を正規化して、学習を安定させる。Conv2dの直後に置く
            nn.BatchNorm2d(32),
            # nn.ReLU(inplace=True)  # inplace=Trueでメモリ節約
            # 負の値を0にする非線形変換。これがないとCNNは線形変換になってしまう
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=2, stride=2)
            # 32x32 → 16x16 のように半分になる
            # 指定した範囲の最大値だけを取り出して、特徴マップのサイズを縮小する
            nn.MaxPool2d(2, 2),
            # ブロック2: 32ch → 64ch, 16x16 → 8x8
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            # ブロック3: 64ch → 128ch, 8x8 → 4x4
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        self.classifier = nn.Sequential(
            # 3次元特徴マップ（128 x 4 x 4）を1次元ベクトルに変換。2048 (=128*4*4) 要素になる
            nn.Flatten(),
            # 入力2048次元 → 出力256次元の全結合層。畳み込みで得た特徴を圧縮しつつ、分類しやすい表現に変換する
            nn.Linear(128 * 4 * 4, 256),
            # 学習中に50%のユニットをランダムに無効化。特定の特徴に依存しすぎるのを防ぎ、過学習を抑える
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# 正規化の値（CIFAR-10 の統計値）
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)

# 訓練用 Data Augmentation を追加
# .Compose()でまとめてDatasetに渡すことが出来る
# Data Augmentation：同じ画像を少し変えて（反転・切り抜きなど）学習データを水増しするテクニック
transform_train = T.Compose([
 T.RandomCrop(32, padding=4), # ランダムに切り抜き
 T.RandomHorizontalFlip(), # 左右反転
 T.ToTensor(),
 T.Normalize(MEAN, STD),
])

# 検証用：Augmentation なし
transform_val = T.Compose([
 T.ToTensor(),
 T.Normalize(MEAN, STD),
])

train_ds = torchvision.datasets.CIFAR10(
 root='./data',
 train=True,
 download=True,
 transform=transform_train
)

val_ds = torchvision.datasets.CIFAR10(
 root='./data', 
 train=False,
 transform=transform_val
)


# =======================================================================================
# データ分割

train_loader = torch.utils.data.DataLoader(
 train_ds, batch_size=128, shuffle=True, num_workers=2
)
val_loader = torch.utils.data.DataLoader(
 val_ds, batch_size=256, shuffle=False, num_workers=2
)

# =======================================================================================
# セットアップ

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CNN().to(device)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1, # 学習率
    momentum=0.9, # 前の更新方向を引き継ぐ
    weight_decay=5e-4 # L2 正則化
)

# 学習率を徐々に下げるスケジューラ
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=100
)

# 損失関数を定義
criterion = nn.CrossEntropyLoss()

# =======================================================================================

# training用の関数
def train_one_epoch(model, loader):
    # .train()：nn.Moduleの機能、CNNクラスで継承してる為使用可能
    model.train() # Dropout / BatchNorm を訓練モードに
    
    total_loss = 0
    correct = 0
    
    for imgs, labels in loader:
    
        imgs = imgs.to(device)
        labels = labels.to(device)
        optimizer.zero_grad() # 勾配をリセット
        outputs = model(imgs) # 順伝播
        loss = criterion(outputs, labels) # 損失計算
        loss.backward() # 逆伝播
        optimizer.step() # パラメータ更新
        total_loss += loss.item() * imgs.size(0)
        # outputs.argmax(1) → 出力の中で最大の値を持つインデックスを取得（予測クラス）
        # labels → 正解クラス
        # (outputs.argmax(1) == labels) → 予測が正解と一致するかのブール値のテンソル
        # .sum().item() → 一致する数を合計して、Pythonの数値に変換
        correct += (outputs.argmax(1) == labels).sum().item()
    
    n = len(loader.dataset)
    return total_loss / n, correct / n

# 検証用関数
def evaluate(model, loader):
    # .eval()：nn.Moduleの機能、Dropout / BatchNorm を評価モードに
    model.eval() 
    correct = 0
    
    with torch.no_grad(): # 勾配計算を無効化（メモリ節約）
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            correct += (model(imgs).argmax(1) == labels).sum().item()
            
    return correct / len(loader.dataset)
    
def main():
    best_val_acc = 0`
    for epoch in range(100): # model = CNN().to(device)
        loss, train_acc = train_one_epoch(model, train_loader) # train_loader = torch.utils.data.DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
        val_acc = evaluate(model, val_loader) # val_loader = torch.utils.data.DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)
        scheduler.step()
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # ベストモデルを保存
            torch.save(model.state_dict(), 'best_model.pth')
        
        if (epoch + 1) % 10 == 0:
            print(f'Epoch {epoch+1:3d}: '
                f'loss={loss:.4f}, '
                f'train={train_acc:.3f}, '
                f'val={val_acc:.3f}')
            
    print(f'Best val accuracy: {best_val_acc:.3f}')
    
if __name__ == '__main__':
    main()    