import cv2
from pypylon import pylon

TARGET_LENGTH = 1152
TARGET_HEIGHT = 1024

##############ip地址：192.168.15.21是右边的相机，正面对着；192.168.15.22是中间的相机，正面对着；192.168.15.23是左边的相机，正面对着；

if __name__ == "__main__":

    # 1. 实例化相机并连接第一台检测到的相机
    tl_factory = pylon.TlFactory.GetInstance()
    devices = tl_factory.EnumerateDevices()

    if not devices:
        raise RuntimeError("未检测到 Basler 相机！请检查 USB/网线连接或 IP 配置。")

    camera = pylon.InstantCamera(tl_factory.CreateDevice(devices[0]))
    camera.Open()

    # 2. 设置图像像素格式 (如 Mono8 灰度 或 BGR8 彩色)
    # camera.PixelFormat.SetValue("Mono8")

    # 3. 开始连续抓取图像
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    converter = pylon.ImageFormatConverter()

    # 将图像转换格式为 OpenCV 支持的 BGR 格式
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

    print("开始读取相机画面，按 'q' 键退出...")
    img_count=0
    while camera.IsGrabbing():
        grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)

        if grabResult.GrabSucceeded():
            # 转换为 NumPy 数组
            image = converter.Convert(grabResult)
            img = image.GetArray()   ###### 2048-2448*3 = 高 * 宽 * 通道

            # print("图像的原始尺寸 高 * 宽 * 通道 = ", img.shape)
            
            resized_img = cv2.resize(img, (TARGET_LENGTH, TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)

            # print("把图像插值到 高 * 宽 * 通道 = ", resized_img.shape)


            # 显示图像
            cv2.imshow("Basler Camera Live", resized_img)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            # filename = f"saved_image_{img_count}.png"
            # cv2.imwrite(filename, img)
            # print(f"成功保存图片: {filename}")
            # img_count += 1
            
            

            # 按 'q' 键退出循环
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        grabResult.Release()

    # 4. 释放资源
    camera.StopGrabbing()
    camera.Close()
    cv2.destroyAllWindows()