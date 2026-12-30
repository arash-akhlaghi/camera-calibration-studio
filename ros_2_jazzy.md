# راهنمای عمومی تشخیص، اجرا و تنظیم دوربین‌ها (ROS 2 Jazzy)

این راهنما به‌صورت عمومی طراحی شده تا بتوانید هر دوربین متصل (سری Intel RealSense، دوربین‌های RGB-D و دوربین‌های استاندارد USB/V4L2) را شناسایی کرده، نام نود آن را در ROS 2 پیدا کنید و پارامترهای تصویر، عمق و فشرده‌سازی آن را تنظیم و ذخیره نمایید.

## ۱. تشخیص و شناسایی دوربین متصل

پیش از اجرای ROS 2، با دستورات زیر نوع دوربین، پورت USB و مسیر دیوایس آن را در لینوکس شناسایی کنید:

```zsh
# ۱. لیست تمام دستگاه‌های USB متصل (برای پیدا کردن برند دوربین مثل Intel، Logitech، Orbbec و...)
lsusb
# بررسی سرعت پورت‌ها (برای دوربین‌های RGB-D باید روی پورت USB 3 یعنی 5000M یا 10000M باشد)
lsusb -t

# ۲. لیست تمام دوربین‌های ویدیویی استاندارد سیستم (V4L2)
v4l2-ctl --list-devices
# یا در صورت نصب نبودن v4l2-utils:
ls -l /dev/video*

# ۳. نمایش مدل و شماره سریال در صورت اتصال دوربین‌های سری Intel RealSense
rs-enumerate-devices --compact
```

پس از اجرای درایور دوربین در ROS 2، نام دقیق نود و تاپیک‌های آن را پیدا کنید:

```zsh
source /opt/ros/jazzy/setup.zsh

# پیدا کردن نام نود دوربین (مثلاً /camera/camera یا /usb_cam)
ros2 node list

# مشاهده تمام تاپیک‌های منتشرشده توسط دوربین
ros2 topic list | grep -iE "camera|image|depth|imu"
```

## ۲. اجرای نود دوربین (ترمینال ۱)

بسته به نوع دوربین متصل، درایور مربوط به آن را اجرا کنید:

### الف) برای دوربین‌های سری Intel RealSense (D415 / D435i / D455 / D456 و...)
```zsh
source /opt/ros/jazzy/setup.zsh

ros2 launch realsense2_camera rs_launch.py \
  camera_name:=camera \
  camera_namespace:=camera \
  rgb_camera.color_profile:=848x480x30 \
  depth_module.depth_profile:=848x480x30 \
  align_depth.enable:=true \
  enable_sync:=true \
  enable_gyro:=true \
  enable_accel:=true \
  unite_imu_method:=2 \
  enable_infra1:=false \
  enable_infra2:=false \
  pointcloud.enable:=false
```
*(اگر دوربین شما IMU ندارد، خطوط `enable_gyro`، `enable_accel` و `unite_imu_method` را حذف کنید.)*

### ب) برای دوربین‌های استاندارد USB (وب‌کم و دوربین‌های V4L2)
```zsh
source /opt/ros/jazzy/setup.zsh

ros2 run usb_cam usb_cam_node_exe --ros-args \
  -p video_device:="/dev/video0" \
  -p image_width:=848 \
  -p image_height:=480 \
  -p framerate:=30.0
```

## ۳. مشاهده و اعمال تنظیمات روی هر دوربین (ترمینال ۲)

ابتدا نام نود دوربین خود را (که در مرحله ۱ پیدا کردید) در متغیر `CAM_NODE` قرار دهید و لیست پارامترهای پشتیبانی‌شده توسط آن دوربین را ببینید:

```zsh
source /opt/ros/jazzy/setup.zsh

# نام نود دوربین خود را اینجا قرار دهید (مثال: /camera/camera)
export CAM_NODE=/camera/camera

# مشاهده تمام پارامترهای قابل تنظیم برای همین دوربین
ros2 param list "$CAM_NODE"
```

### الف) تنظیمات عمق، لیزر و فیلترها (مخصوص دوربین‌های RGB-D / RealSense)
```zsh
# --- تنظیمات ماژول عمق و لیزر ---
ros2 param set "$CAM_NODE" depth_module.visual_preset 4
ros2 param set "$CAM_NODE" depth_module.emitter_enabled 1
ros2 param set "$CAM_NODE" depth_module.laser_power 360.0
ros2 param set "$CAM_NODE" depth_module.thermal_compensation true
ros2 param set "$CAM_NODE" depth_module.auto_exposure_roi.top 100
ros2 param set "$CAM_NODE" clip_distance -1.0

# --- فیلترهای پس‌پردازش عمق (هر دو کلید disparity باید با هم فعال باشند) ---
ros2 param set "$CAM_NODE" disparity_filter.enable true
ros2 param set "$CAM_NODE" disparity_to_depth.enable true
ros2 param set "$CAM_NODE" spatial_filter.enable true
ros2 param set "$CAM_NODE" spatial_filter.holes_fill 2
ros2 param set "$CAM_NODE" temporal_filter.enable false
ros2 param set "$CAM_NODE" hole_filling_filter.enable false
ros2 param set "$CAM_NODE" colorizer.enable false

# --- غیرفعال کردن استریم‌های اضافه برای جلوگیری از افت فریم ---
ros2 param set "$CAM_NODE" enable_infra1 false
ros2 param set "$CAM_NODE" pointcloud.enable false
```

> **نکته مهم:** اگر `disparity_filter.enable` روشن باشد ولی `disparity_to_depth.enable` خاموش بماند، استریم عمق منتشر نمی‌شود یا فرمت آن تغییر می‌کند. همیشه این دو پارامتر را با هم `true` یا با هم `false` کنید.

### ب) تنظیمات دوربین رنگ (RGB) و کیفیت فشرده‌سازی
```zsh
# --- تنظیمات نوردهی و تصویر برای محیط‌های با نور متغیر ---
ros2 param set "$CAM_NODE" rgb_camera.enable_auto_exposure true
ros2 param set "$CAM_NODE" rgb_camera.auto_exposure_priority false
ros2 param set "$CAM_NODE" rgb_camera.enable_auto_white_balance true
ros2 param set "$CAM_NODE" rgb_camera.auto_exposure_roi.top 0
ros2 param set "$CAM_NODE" rgb_camera.auto_exposure_roi.bottom 240
ros2 param set "$CAM_NODE" rgb_camera.gamma 180
ros2 param set "$CAM_NODE" rgb_camera.contrast 40
ros2 param set "$CAM_NODE" rgb_camera.brightness -15
ros2 param set "$CAM_NODE" rgb_camera.sharpness 65
ros2 param set "$CAM_NODE" rgb_camera.power_line_frequency 1

# --- کیفیت فشرده‌سازی JPEG برای ضبط سبک‌تر ---
ros2 param set "$CAM_NODE" .camera.color.image_raw.compressed.jpeg_quality 95
```
*(در دوربین‌های غیراز RealSense، نام پارامترها ممکن است بدون پیشوند `rgb_camera.` باشد؛ نام دقیق را از خروجی `ros2 param list "$CAM_NODE"` بردارید.)*

## ۴. بررسی صحت استریم‌ها، TF و پارامترها

قبل از شروع ضبط، با دستورات زیر از فرمت عمق، نرخ فریم، تبدیل‌های ثابت (`/tf_static`) و ثبت شدن پارامترها مطمئن شوید:

```zsh
# ۱. بررسی فرمت و ابعاد استریم عمق (مسیر تاپیک را در صورت نیاز مطابق دوربین خود تغییر دهید)
timeout 3s ros2 topic echo --once --no-arr /camera/camera/aligned_depth_to_color/image_raw | grep -E "encoding|width|height"

# ۲. بررسی نرخ واقعی انتشار تصویر (Hz)
timeout 5s ros2 topic hz /camera/camera/color/image_raw/compressed

# ۳. بررسی وجود فریم‌های دوربین و IMU در /tf_static
ros2 topic echo --once /tf_static | grep -E "frame_id|child_frame_id"

# ۴. چاپ و بررسی یکجای تمام پارامترهای تنظیم‌شده روی نود انتخابی
for p in \
  depth_module.visual_preset \
  depth_module.emitter_enabled \
  depth_module.laser_power \
  depth_module.thermal_compensation \
  depth_module.auto_exposure_roi.top \
  clip_distance \
  disparity_filter.enable \
  disparity_to_depth.enable \
  spatial_filter.enable \
  spatial_filter.holes_fill \
  temporal_filter.enable \
  hole_filling_filter.enable \
  colorizer.enable \
  enable_infra1 \
  pointcloud.enable \
  rgb_camera.enable_auto_exposure \
  rgb_camera.auto_exposure_priority \
  rgb_camera.enable_auto_white_balance \
  rgb_camera.auto_exposure_roi.top \
  rgb_camera.auto_exposure_roi.bottom \
  rgb_camera.gamma \
  rgb_camera.contrast \
  rgb_camera.brightness \
  rgb_camera.sharpness \
  rgb_camera.power_line_frequency \
  .camera.color.image_raw.compressed.jpeg_quality; do
  printf "%-48s -> %s\n" "$p" "$(ros2 param get "$CAM_NODE" "$p" 2>/dev/null | tr '\n' ' ')"
done
```

## ۵. ذخیره بکاپ پارامترها در فایل YAML

برای مستندسازی تنظیمات دقیق هر دوربین پیش از شروع ضبط، تمام پارامترهای نود را در یک فایل YAML ذخیره کنید:

```zsh
ros2 param dump "$CAM_NODE" > camera_params.yaml
```