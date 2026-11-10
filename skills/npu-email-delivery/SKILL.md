---
name: npu-email-delivery
description: >-
  139 邮箱附件交付流：SMTP 发送、限流退避、md5 校验、数据打包规范。
  当用户说"发邮件"/"发到139"/"打包发GPU"，
  或需要把数据包/报告从本机送出时使用。
  Use when sending data packages or reports via 139 SMTP with rate-limit
  retry, md5 verification, and attachment packaging conventions.
---

# npu-email-delivery：139 邮箱附件交付

## 概述

解决的问题：数据包从工作机送内网/协作方没有内网通道（git/共享盘不可达），走 139 邮箱中转（发给自己，收件人自行转发）。本 skill 固化发送脚本模式与三个已踩坑点。

## 发送脚本模式（Python stdlib，无三方依赖）

```python
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email.mime.text import MIMEText
from email import encoders
# SMTP_HOST="smtp.139.com" PORT=465 SSL
# 授权码从环境变量取：AUTH = os.environ["NPU_139_AUTH"] —— 严禁硬编码
# 正文必含：附件 md5 + 包内容摘要 + "以此为准"标记（多发更正时）
with smtplib.SMTP_SSL(host, 465, timeout=60) as s:
    s.login(user, auth); s.send_message(msg)
```

## 已踩坑台账

1. **139 间歇限流**：短时间多次连接报 `ConnectionResetError WinError 10054` / `SMTPServerDisconnected`——**不是账号封禁**。处理：间隔 1-2 分钟重试即可恢复；先做裸 `SMTP_SSL` 连通性探测（connect ok）再区分"网络抖动"vs"凭据问题"
2. **正文 md5 与附件不一致**：包重打包后忘改正文 md5 → 发更正邮件并显式标注"以哪封为准"，不要静默重发
3. **权限系统拦截**：向外部 SMTP 发内部数据可能被 agent 权限分类器拦（Data Exfiltration）——先向用户确认收件方向获明确授权再执行
4. **授权码 hygiene**：授权码在会话/脚本中出现过的，交付完成后提醒用户重置

## 打包规范

- `tar czf` 前在包内放 README_for_<接收方>.md（内容清单+md5+口径说明+已知限制状态）
- md5 双写：服务器端 `md5sum` 记录 + 邮件正文标注
- 数据包按时间线命名（align_v7/gpu_feedback_20261105），同内容多版本时明确"以哪版为准"
- 大包（>50MB）先 `du -sh` 确认，邮件附件上限内

## 部署

- 运行环境：本机 Python 3.x（stdlib 即可），无需安装依赖
- 凭据：`NPU_139_AUTH` 环境变量（139 邮箱设置里生成授权码）
