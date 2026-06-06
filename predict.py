import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torch.nn.functional as F
import time
import csv
import os

from network import define_tsnet 

class ImageFolderWithPaths(ImageFolder):
    """Mở rộng ImageFolder để trả về thêm đường dẫn của bức ảnh"""
    def __getitem__(self, index):
        original_tuple = super(ImageFolderWithPaths, self).__getitem__(index)
        path = self.imgs[index][0]
        return original_tuple + (path,)

if __name__ == "__main__":

    test_dir = '../dataset/PlantDoc-Dataset/test'
    model_path = './results/st_baseline/st-plantdoc-r110-r20/model_best.pth.tar'
    csv_output_file = 'Result_R110_R20.csv' 

    batch_size = 32
    num_class = 38
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Đang chuẩn bị dữ liệu Test...")
    test_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_dataset = ImageFolderWithPaths(root=test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    class_names = test_dataset.classes 

    print("Đang tải kiến trúc và trọng số mạng Trò (Student)...")
    net = define_tsnet(name='resnet20', num_class=num_class, cuda=True if torch.cuda.is_available() else False)

    checkpoint = torch.load(model_path, map_location=device)
    print(checkpoint.keys())
    net.load_state_dict(checkpoint['snet'])
    net.to(device)
    net.eval()

    correct = 0
    total = 0

    print(f"\nBắt đầu đánh giá và ghi log cho {len(test_dataset)} ảnh test...")
    start_time = time.time()

    # Mở file CSV để ghi
    with open(csv_output_file, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Ghi dòng tiêu đề
        writer.writerow(['Đường_dẫn_ảnh', 'Nhãn_thực_tế', 'Mô_hình_dự_đoán', 'Độ_tự_tin', 'Kết_quả'])

        with torch.no_grad():
            # Lấy thêm biến 'paths' từ DataLoader
            for i, (images, labels, paths) in enumerate(test_loader):
                images = images.to(device)
                labels = labels.to(device)
                
                # Đưa batch ảnh qua mạng
                _, _, _, _, _, outputs = net(images)
                
                # Tính xác suất (Softmax) và dự đoán
                probabilities = F.softmax(outputs, dim=1)
                confidences, predicted = torch.max(probabilities, 1)
                
                # Thống kê Accuracy tổng
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                # Duyệt từng ảnh trong Batch hiện tại để ghi vào CSV
                for j in range(len(paths)):
                    true_class = class_names[labels[j].item()]
                    pred_class = class_names[predicted[j].item()]
                    conf_percent = confidences[j].item() * 100
                    
                    # Phân loại Đúng/Sai
                    status = "Đúng" if true_class == pred_class else "SAI"
                    
                    # Ghi 1 dòng vào file CSV
                    writer.writerow([paths[j], true_class, pred_class, f"{conf_percent:.2f}%", status])
                
                # In tiến độ lên màn hình cho đỡ chán
                if (i + 1) % 10 == 0:
                    print(f"Đã xử lý {i + 1}/{len(test_loader)} batches...")

    accuracy = 100 * correct / total
    end_time = time.time()

    print("\n" + "=" * 50)
    print("TỔNG KẾT ĐÁNH GIÁ:")
    print("=" * 50)
    print(f"Tổng số ảnh:         {total}")
    print(f"Số ảnh đoán đúng:    {correct}")
    print(f"Độ chính xác (Acc):  {accuracy:.2f}%")
    print(f"Thời gian chạy:      {end_time - start_time:.2f} giây")
    print(f"Đã lưu kết quả chi tiết vào file: {csv_output_file}")
    print("=" * 50)