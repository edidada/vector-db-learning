# Milvus standalone WSL 二进制部署与运维 SOP

本文记录在本机 **WSL2（Ubuntu 24.04.1）** 中以**新建专用用户 `milvus`（用户名 + 密码）**部署 **Milvus v3.0.8 standalone 二进制**的完整过程与日常运维步骤，部署版本、环境变量、端口、数据路径与 GitHub Actions（`.github/workflows/milvus-ci.yml`）保持完全一致。

> 说明：Milvus 3.0.x 官方 Release 只发布 Docker Compose 配置文件，**不提供 RPM/DEB/二进制 tarball**（官方文档明确说明 3.0.x 仅 Docker Compose）。因此“二进制部署”采用：从官方 amd64 镜像 `milvusdb/milvus:v3.0.8` 中提取 `/milvus/bin/milvus`、`/milvus/configs`、`/milvus/lib` 载荷并校验 sha256，再以 systemd 服务直接运行 `milvus run standalone`，不依赖 Docker。

---

## 1. 与 GitHub Actions 的一致性对照

| 项目 | GitHub Actions | WSL 二进制部署（本文） |
| --- | --- | --- |
| Milvus 版本 | v3.0.8（`milvusdb/milvus:v3.0.8`） | v3.0.8（同一镜像 amd64 digest `sha256:83995ce2a06b2c94b399b364dec053d3d2cd59733945f2a7cb91a0cf5a6ca6ec` 提取） |
| 部署形态 | `standalone_embed.sh start` 单容器 | `/opt/milvus/bin/milvus run standalone` 直接进程（systemd 托管） |
| 运行用户 | 容器内 `milvus` | WSL 新建 Linux 用户 `milvus`（uid 1001，带密码） |
| 核心环境变量 | `ETCD_USE_EMBED=true`、`COMMON_STORAGETYPE=local`、`DEPLOY_MODE=STANDALONE` | 相同，另加 `ETCD_DATA_DIR=/var/lib/milvus/etcd`、`ETCD_CONFIG_PATH=/opt/milvus/configs/embedEtcd.yaml` 等镜像原生环境 |
| 端口 | 19530（gRPC）、9091（HTTP 健康检查）、2379（内嵌 etcd） | 相同（实测监听 `*:19530`、`*:9091`、`*:2379`） |
| 数据路径 | `/var/lib/milvus`（挂载卷） | `/var/lib/milvus`（本地目录，owner `milvus`） |
| 配置文件 | `embedEtcd.yaml`、`user.yaml` + 镜像内 `configs/milvus.yaml` | 相同，放在 `/opt/milvus/configs/` |
| 健康检查 | `http://127.0.0.1:9091/healthz` | 相同（返回 `OK`） |
| 鉴权 | 开启：部署脚本向容器注入 `COMMON_SECURITY_AUTHORIZATIONENABLED=true`，CI 用默认 `root:Milvus` | 开启：systemd unit 设置 `COMMON_SECURITY_AUTHORIZATIONENABLED=true`，默认密码已修改为强密码（存 `/root/milvus_wsl_credentials.txt`） |
| 测试套件 | `pytest`（17 项，含鉴权拒绝、图片向量检索、高像素辅助测试）+ `python -m vector_db_learning.demo` + `image_demo` + `high_res_benchmark` | 相同：**17 passed in 39.32s**（`MILVUS_TOKEN` 从凭据文件读取），demo 输出一致 |

二进制文件 sha256：`ca85e665edeb51e51a30c76487c0fbc468eaf00a6f96da9dedc4c7264a02ab6c`（`/opt/milvus/bin/milvus`）。

---

## 2. 环境与账号

| 项目 | 实测值 |
| --- | --- |
| 主机 | Windows 11 + WSL2，内核 `6.18.33.2-microsoft-standard-WSL2` |
| 发行版 | Ubuntu 24.04.1 LTS（`x86_64`，systemd 已启用） |
| CPU / 内存 | 16 vCPU / 13 GiB（WSL 分配） |
| 磁盘可用 | 约 916 GB（部署前） |
| 专用用户 | `milvus`（uid 1001，`/bin/bash`，家目录 `/home/milvus`） |
| 用户密码 | 通过 `chpasswd` 设置；**不在公开仓库记录**，保存在本机 `/root/milvus_wsl_credentials.txt`（`chmod 600`，仅 root 可读） |
| Milvus 鉴权 | 已开启（`COMMON_SECURITY_AUTHORIZATIONENABLED=true`）；超级用户 `root`，默认密码 `Milvus` 已修改为强密码，同样只记录在 `/root/milvus_wsl_credentials.txt` 的 `milvus_root_password` / `milvus_token` 字段中 |
| Python 虚拟环境 | `/home/milvus/.venv`：Python 3.12.3、`pymilvus==3.0.7`、`pytest 9.2.0`、`pillow>=10.0` |
| 服务管理 | systemd unit：`/etc/systemd/system/milvus-standalone.service`（已 `enable`，随 WSL 启动自启） |

> 安全提示：WSL 默认登录用户仍为 `wdidada`，未修改 `/etc/wsl.conf`。Milvus 已开启鉴权，连接需 `root:<密码>`（Attu 填 Username `root` + Password）；不要把 19530 暴露到公网。

---

## 3. 目录与端口规划

| 路径 | 内容 | 属主 / 权限 |
| --- | --- | --- |
| `/opt/milvus/bin/milvus` | Milvus 主二进制（约 278 MB） | `milvus:milvus` 755 |
| `/opt/milvus/configs/` | 镜像自带配置（`milvus.yaml` 等）+ 新增 `embedEtcd.yaml`、`user.yaml` | `milvus:milvus` 可读 |
| `/opt/milvus/lib/` | 依赖动态库、`ossl-modules`、`libjemalloc.so` 等 | `milvus:milvus` 755/644 |
| `/var/lib/milvus/` | 运行数据：`data/`、`etcd/`、`rdb_data/`、`rdb_data_meta_kv/` | `milvus:milvus` |
| `/var/log/milvus/` | 预留日志目录（实际日志进 systemd journal） | `milvus:milvus` |
| `/home/milvus/.venv/` | 测试/运维 Python 虚拟环境 | `milvus:milvus` |
| `/etc/systemd/system/milvus-standalone.service` | systemd 服务定义 | `root:root` 644 |
| `/root/milvus_wsl_credentials.txt` | 用户名/密码记录（仅本机） | `root:root` 600 |

端口：`19530` gRPC、`9091` HTTP 健康检查（`/healthz`）、`2379` 内嵌 etcd。

实测磁盘占用：`/opt/milvus` 约 1.2 GB，`/var/lib/milvus` 跑完测试/demo 后约 272 MB；服务常驻内存约 324–339 MB（PSS 统计口径为 cgroup `MemoryCurrent`）。

---

## 4. 部署 SOP（从零复现）

以下命令在 Windows 上通过 `wsl -u root` 以 root 身份执行（`wsl -u root` 是 Windows 侧入口，无需交互输密码）。

### 4.1 创建专用用户与目录

```bash
wsl -u root bash -lc '
  id milvus >/dev/null 2>&1 || useradd -m -s /bin/bash milvus
  echo "milvus:<设置强密码>" | chpasswd
  install -d -o milvus -g milvus -m 755 /opt/milvus /var/lib/milvus /var/log/milvus
'
```

- 修改密码：`wsl -u root passwd milvus`。
- 从已有 WSL shell 切换：`su - milvus`（输入密码）；从 Windows 直接以该用户进入：`wsl -u milvus`（WSL 入口不需要密码）。
- 部署用户不在 `sudo` 组（最小权限）；管理操作统一走 `wsl -u root` 或 `runuser -u milvus -- <cmd>`。

### 4.2 安装系统依赖（libaio）

Ubuntu 24.04 默认没有 `libaio.so.1`，Milvus 二进制启动会报 `error while loading shared libraries: libaio.so.1`：

```bash
wsl -u root bash -lc '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq libaio1t64
  [ -e /usr/lib/x86_64-linux-gnu/libaio.so.1 ] || \
    ln -s /usr/lib/x86_64-linux-gnu/libaio.so.1t64 /usr/lib/x86_64-linux-gnu/libaio.so.1
  ldconfig
'
```

### 4.3 获取 Milvus v3.0.8 二进制载荷（从官方镜像提取并校验）

WSL 内直连 `registry-1.docker.io` / `auth.docker.io` 经常超时，脚本默认走 DaoCloud 镜像站（`docker.m.daocloud.io` + `m.daocloud.io` 取 token），并逐层校验 sha256 与官方 manifest digest 一致。

```bash
wsl -u root bash -lc '
  python3 /mnt/d/develops/git/github/db/vector-db-learning/scripts/fetch_milvus_payload.py \
    --tag v3.0.8 --target /opt/milvus
'
```

脚本动作（`scripts/fetch_milvus_payload.py`，见仓库）：

1. 拉取 manifest list → 选 `linux/amd64` digest `sha256:83995ce2...` → 取 manifest。
2. 仅下载并提取载荷层：layer 4（`/milvus/bin/milvus`，82.0 MiB）、layer 5（`/milvus/configs`，0.1 MiB）、layer 6（`/milvus/lib`，375.3 MiB）、layer 7（`/milvus/configs/ssl/fipsmodule.cnf`，438 B）；跳过基础系统层 0–3 与空的 layer 8。
3. 每层校验 sha256 后 `tar --no-same-owner -xzf ... -C /opt`，得到 `/opt/milvus/{bin,configs,lib}`。
4. `chown -R milvus:milvus /opt/milvus`，并 `chmod -R u+rwX,go+rX /opt/milvus`、`chmod 755 /opt/milvus/bin/milvus`（修复镜像 tar 中部分目录 500/600 的偏紧权限）。

实测下载速度约 10–13 MiB/s，总耗时约 50 秒。可用 `--keep-layers` 保留 `/var/cache/milvus-dist/layers` 缓存。

### 4.4 写入 standalone 配置并准备数据目录

```bash
wsl -u root bash -lc '
cat > /opt/milvus/configs/embedEtcd.yaml <<EOF
listen-client-urls: http://0.0.0.0:2379
advertise-client-urls: http://0.0.0.0:2379
quota-backend-bytes: 4294967296
auto-compaction-mode: revision
auto-compaction-retention: '\''1000'\''
EOF
echo "# Extra config to override default milvus.yaml" > /opt/milvus/configs/user.yaml
install -d -o milvus -g milvus -m 750 /var/lib/milvus/etcd /var/lib/milvus/data
chown -R milvus:milvus /opt/milvus /var/lib/milvus /var/log/milvus
chmod 644 /opt/milvus/configs/embedEtcd.yaml /opt/milvus/configs/user.yaml
'
```

`milvus.yaml` 中默认 `localStorage.path: /var/lib/milvus/data/`、`rocksmq.path: /var/lib/milvus/rdb_data`、代理端口 `19530`，与 GitHub Actions 容器内默认值一致；`embedEtcd.yaml` 内容与官方 `standalone_embed.sh` 生成的完全一致。

### 4.5 注册 systemd 服务

```bash
wsl -u root bash -lc '
cat > /etc/systemd/system/milvus-standalone.service <<EOF
[Unit]
Description=Milvus Standalone v3.0.8 (binary deployment, WSL)
Documentation=https://milvus.io/docs
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=milvus
Group=milvus
WorkingDirectory=/opt/milvus
Environment=PATH=/opt/milvus/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
Environment=LD_LIBRARY_PATH=/opt/milvus/lib:/usr/lib
Environment=LD_PRELOAD=:/opt/milvus/lib/libjemalloc.so
Environment=OPENSSL_MODULES=/opt/milvus/lib/ossl-modules
Environment=OPENBLAS_NUM_THREADS=1
Environment=MALLOC_CONF=background_thread:true
Environment=ETCD_USE_EMBED=true
Environment=ETCD_DATA_DIR=/var/lib/milvus/etcd
Environment=ETCD_CONFIG_PATH=/opt/milvus/configs/embedEtcd.yaml
Environment=COMMON_STORAGETYPE=local
Environment=DEPLOY_MODE=STANDALONE
Environment=COMMON_SECURITY_AUTHORIZATIONENABLED=true
ExecStart=/opt/milvus/bin/milvus run standalone
Restart=on-failure
RestartSec=5
TimeoutStopSec=60
LimitNOFILE=65536
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now milvus-standalone.service
'
```

`LD_LIBRARY_PATH`、`LD_PRELOAD`、`OPENSSL_MODULES`、`OPENBLAS_NUM_THREADS`、`MALLOC_CONF` 均照搬官方镜像的环境变量；`ETCD_*`、`COMMON_STORAGETYPE`、`DEPLOY_MODE`、`COMMON_SECURITY_AUTHORIZATIONENABLED=true` 与 GitHub Actions 的 `standalone_embed.sh`（已由部署脚本注入鉴权变量）一致。

### 4.6 启动验证

```bash
wsl -u root bash -lc '
  for i in $(seq 1 60); do
    curl -fsS -m 2 http://127.0.0.1:9091/healthz && break
    sleep 2
  done
  systemctl --no-pager status milvus-standalone.service | head -12
  ss -lntp | grep -E ":19530|:9091|:2379"
'
```

实测：启动约 2–4 秒后 `/healthz` 返回 `OK`，服务 `active (running)`，三个端口均监听在 `*`。

### 4.7 开启鉴权并修改 root 默认密码（已执行）

开启前 `client.list_collections()` 无需凭据即可访问；开启后无凭据连接被拒绝。步骤：

1. systemd unit 已加入 `Environment=COMMON_SECURITY_AUTHORIZATIONENABLED=true`（也可写在 `/opt/milvus/configs/user.yaml`：`common.security.authorizationEnabled: true`），`systemctl daemon-reload && systemctl restart milvus-standalone`。
2. 开启后默认超级用户 `root`、初始密码 `Milvus`；登录成功后立即修改默认密码（pymilvus 3.0.7 签名）：

```python
from pymilvus import MilvusClient
c = MilvusClient(uri="http://127.0.0.1:19530", token="root:Milvus", timeout=10)
c.update_password(user_name="root", old_password="Milvus", new_password="<强密码>")
```

3. 实测结果：无凭据连接报 `MilvusException (code=2)` 被拒绝；新 token 可列出 `kb_docs` 并查到 4 条数据；旧 `root:Milvus` 被拒绝（`_InactiveRpcError`）。新密码与 `milvus_token=root:<新密码>` 追加记录在 `/root/milvus_wsl_credentials.txt`（root-only，不进入公开仓库）。
4. Attu 连接时填写：Milvus Address `http://localhost:19530`，Username `root`，Password `<新密码>`；开启后 Attu 的 Users/RBAC 页面可正常使用。

---

## 5. 验证：与 CI 同一套鉴权开启后的测试（历史记录）

> 当前约定：代码测试只在 GitHub Actions 上执行；WSL 仅用于 Milvus 部署与运维。本节命令与结果保留为历史记录，不再作为日常测试步骤。

```bash
wsl -u root bash -lc '
  TOKEN=$(grep "^milvus_token=" /root/milvus_wsl_credentials.txt | cut -d= -f2-)
  cd /mnt/d/develops/git/github/db/vector-db-learning
  runuser -u milvus -- env MILVUS_URI=http://127.0.0.1:19530 MILVUS_TOKEN="$TOKEN" \
    /home/milvus/.venv/bin/pytest -q -p no:cacheprovider
  runuser -u milvus -- env MILVUS_URI=http://127.0.0.1:19530 MILVUS_TOKEN="$TOKEN" PYTHONPATH=src \
    /home/milvus/.venv/bin/python -m vector_db_learning.demo
  runuser -u milvus -- env MILVUS_URI=http://127.0.0.1:19530 MILVUS_TOKEN="$TOKEN" PYTHONPATH=src \
    /home/milvus/.venv/bin/python -m vector_db_learning.image_demo
'
```

实测结果（2026-12-29，鉴权开启）：

- `pytest -q -p no:cacheprovider`：**17 passed in 39.32s**（原有 11 个 CRUD/鉴权用例 + 4 个图片向量检索用例 + 2 个高像素辅助用例）；不加 `-p no:cacheprovider` 时仅多一条 `.pytest_cache` 无法写入 `/mnt/d` 的 drvfs 警告，不影响结果。
- `demo` 输出与 GitHub Actions 一致：insert 4 rows → query `category == vector-db` 返回 `doc_id` 2、4 → search `unit(1)` 最近为 `doc_id=2 (score=1.0)` → filtered search 2、4 → upsert `doc_id=3` 后仍 4 rows → delete `doc_id=4` 后 3 rows；持久化集合 `kb_docs` 仍保持 4 条不变。
- `image_demo`：入库 4 张测试图到临时 collection `image_assets_demo`（结束后 drop），`red_circle` JPEG 变体 Top-1 `score=0.9972`、Top-2 `orange_bars score=0.2278`，按 URI 取回原图 `465 bytes` 且 `sha256_match=True`；持久化集合 `kb_docs` 不受影响。
- `high_res_benchmark`（`BENCH_SAMPLES=16 BENCH_GRID=32`）：通过 ScienceDB HTTP Range 抽样 16 张 GZMH-GLAND 1024×1024 PNG（9 train / 7 test），Milvus 入库 16 行 3072 维向量（HNSW/COSINE，入库 0.53s），同尺寸 JPEG(q=85) 变体查询 **Recall@1=1.0、Recall@3=1.0**，URI 取回原图 sha256 校验 16/16 通过，检索延迟 avg 17.522 ms / p50 16.931 ms / p95 19.985 ms；详见 [high-res-image-benchmark.md](./high-res-image-benchmark.md)。
- 健康检查：`curl -fsS http://127.0.0.1:9091/healthz` → `OK`；服务状态 `active (running)`，`MemoryCurrent≈234MB`（重启后空闲时）。

---

## 6. 日常运维 SOP

> 统一通过 `wsl -u root` 执行 systemd 操作（或 `wsl` 进入 Ubuntu 后 `sudo systemctl ...`，输入 wdidada 的密码）。

| 操作 | 命令 |
| --- | --- |
| 查看状态 | `wsl -u root systemctl status milvus-standalone --no-pager` |
| 启动 / 停止 / 重启 | `wsl -u root systemctl start\|stop\|restart milvus-standalone` |
| 开机自启开关 | `wsl -u root systemctl enable\|disable milvus-standalone` |
| 健康检查 | `wsl bash -lc 'curl -fsS http://127.0.0.1:9091/healthz'` |
| 端口监听 | `wsl -u root bash -lc 'ss -lntp \| grep -E ":19530\|:9091\|:2379"'` |
| 实时日志 | `wsl -u root journalctl -u milvus-standalone -f` |
| 最近 N 行日志 | `wsl -u root journalctl -u milvus-standalone -n 200 --no-pager` |
| 按关键字查错 | `wsl -u root journalctl -u milvus-standalone --no-pager \| grep -iE "error\|panic\|fatal"` |
| 以 milvus 用户执行运维命令 | `wsl -u root runuser -u milvus -- <cmd>`，或 Windows 侧 `wsl -u milvus` 直接进入（登录 shell 也可 `su - milvus` 输密码） |
| 查看进程资源 | `wsl -u root systemctl show milvus-standalone -p MainPID -p MemoryCurrent -p ActiveState -p User` |
| 查看二进制/配置校验值 | `wsl bash -lc 'sha256sum /opt/milvus/bin/milvus /etc/systemd/system/milvus-standalone.service'` |
| 查看鉴权配置 | `wsl -u root bash -lc 'grep AUTHORIZATION /etc/systemd/system/milvus-standalone.service'` |
| 修改 Milvus root 密码 | 用 `MilvusClient(uri=..., token="root:<旧密码>").update_password(user_name="root", old_password="<旧密码>", new_password="<新密码>")`，并同步更新 `/root/milvus_wsl_credentials.txt` |
| 从本机取 token（不落盘回显） | `wsl -u root bash -lc 'TOKEN=$(grep "^milvus_token=" /root/milvus_wsl_credentials.txt \| cut -d= -f2-); ... env MILVUS_TOKEN="$TOKEN" ...'` |
| Attu 连接填写 | Address `http://localhost:19530`，Username `root`，Password 见 `/root/milvus_wsl_credentials.txt` 的 `milvus_root_password`，TLS 关闭，Database `default` |

### 6.1 备份

```bash
wsl -u root bash -lc '
  systemctl stop milvus-standalone
  tar -C / -czf /var/backups/milvus-backup-$(date +%Y%m%d%H%M%S).tar.gz \
    opt/milvus/configs var/lib/milvus etc/systemd/system/milvus-standalone.service
  systemctl start milvus-standalone
'
```

备份内容：配置（`/opt/milvus/configs`）+ 数据（`/var/lib/milvus`）+ systemd unit；二进制可由脚本按 digest 重建，不必备份（如需离线恢复可一并打包 `/opt/milvus/bin` 与 `/opt/milvus/lib`）。

### 6.2 恢复

1. `systemctl stop milvus-standalone`
2. 解包备份到 `/`（`tar -C / -xzf <backup>.tar.gz`），确认 `/var/lib/milvus` 属主仍为 `milvus:milvus`
3. `systemctl start milvus-standalone`，等待 `healthz=OK`，跑 `pytest` 验证

### 6.3 升级（以 v3.0.x 新 tag 为例）

1. 备份（见 6.1），确认新 tag 镜像 digest 并核对官方 release notes / 兼容性
2. `systemctl stop milvus-standalone`
3. 用新 tag 重新提取载荷：`wsl -u root python3 <repo>/scripts/fetch_milvus_payload.py --tag vX.Y.Z --target /opt/milvus`
4. 如新版本配置项有变化，diff 对比 `/opt/milvus/configs/milvus.yaml`，同步 `embedEtcd.yaml` 与 unit 中的版本说明
5. `systemctl start milvus-standalone`，观察 journal，`healthz=OK` 后执行 `pytest` 与 demo
6. 失败则回滚：停服务 → 恢复备份的 `/opt/milvus/configs` 与 `/var/lib/milvus` → 用旧 tag 重新提取二进制 → 启动验证

### 6.4 卸载

```bash
wsl -u root bash -lc '
  systemctl disable --now milvus-standalone
  rm -f /etc/systemd/system/milvus-standalone.service
  systemctl daemon-reload
  rm -rf /opt/milvus /var/lib/milvus /var/log/milvus /var/cache/milvus-dist
  userdel -r milvus
  rm -f /root/milvus_wsl_credentials.txt
'
```

---

## 7. 问题列表与解决方式（实测）

| # | 问题 | 原因 | 解决方式 |
| --- | --- | --- | --- |
| 1 | Milvus 3.0.x 找不到官方二进制/RPM/DEB 包 | 官方 3.0.x Release 仅发布 `milvus-standalone-docker-compose.yaml`，文档明确不提供 RPM/DEB | 从官方 amd64 镜像提取 `/milvus/bin/milvus`、`configs`、`lib` 载荷（脚本逐层校验 sha256 与官方 digest） |
| 2 | WSL 内 `auth.docker.io` / `registry-1.docker.io` 连接超时 | 本地网络访问 Docker Hub 不稳定 | 改用 DaoCloud 镜像站 `m.daocloud.io` 取 token + `docker.m.daocloud.io` 拉 manifest/blob，digest 与 Docker Hub 一致；脚本支持 `--mirror/--token-url` 替换 |
| 3 | 二进制启动报 `error while loading shared libraries: libaio.so.1` | Ubuntu 24.04 未预装 libaio，且 t64 包名变为 `libaio1t64` | `apt-get install -y libaio1t64` 并创建软链 `libaio.so.1 -> libaio.so.1t64`，`ldconfig` 后 `ldd` 无缺失 |
| 4 | 解包后 `milvus` 用户访问 `/opt/milvus/lib`、`configs` 报 Permission denied | 镜像层 tar 中部分目录/文件权限偏紧（500/600），叠加 root 提取 | `chown -R milvus:milvus /opt/milvus` + `chmod -R u+rwX,go+rX /opt/milvus` + `chmod 755 bin/milvus` |
| 5 | `pytest` 提示 `.pytest_cache` 无法写入 `/mnt/d/...` | WSL 访问 Windows 盘符（drvfs）权限受限 | 不影响测试结果；加 `-p no:cacheprovider` 可消除，或把仓库放到 WSL 原生文件系统 |
| 6 | 虚拟环境里直接 `python -m vector_db_learning.demo` 报 `No module named vector_db_learning` | venv 只装了 pymilvus/pytest，未安装本仓库包 | 加 `PYTHONPATH=src`（或 `pip install -e ".[dev]"`）运行 |
| 7 | `milvus version` 子命令报 `unknown command : version` | v3.0.8 二进制只支持 `milvus run [server type]` | 版本以镜像 tag/digest 为准，不在运维脚本中调用 `milvus version` |
| 8 | Attu 提示 `Milvus authorization is not enabled. Enable it via common.security.authorizationEnabled ...` | 服务端未开启鉴权，Attu 的 Users/RBAC 页面给出提示（非报错） | 在 systemd unit 增加 `Environment=COMMON_SECURITY_AUTHORIZATIONENABLED=true` 并重启；GitHub Actions 的部署脚本同步向容器注入该环境变量，保持两边一致 |
| 9 | 开启鉴权后无凭据的 `MilvusClient`、`pytest`、`demo` 连接失败 | 所有请求都需要 token 或用户名/密码，默认 `root`/`Milvus` 必须尽快改密 | `DocumentStore` 新增 `token` / `user` / `password` 参数；测试与 demo 读取 `MILVUS_TOKEN`（或 `MILVUS_USER`/`MILVUS_PASSWORD`）环境变量；WSL 运行前从 `/root/milvus_wsl_credentials.txt` 取 token；CI 使用 `MILVUS_TOKEN=root:Milvus`；旧默认密码已验证被拒绝 |

---

## 8. 操作结论

- 已在 WSL Ubuntu 24.04.1 中创建专用用户 **`milvus`**（带密码，凭证仅保存在 `/root/milvus_wsl_credentials.txt` 和交付说明中，不进入公开仓库），实现**非 root、二进制方式**部署 Milvus v3.0.8 standalone。
- 部署与 GitHub Actions **同版本（v3.0.8，同镜像 digest）、同环境变量语义、同端口（19530/9091/2379）、同数据路径（/var/lib/milvus）、同鉴权开启状态**；同一套测试验证：**17 passed in 39.32s**（含无凭据拒绝、图片向量检索与高像素辅助用例），demo 输出与 CI 一致。
- 鉴权已开启：默认 `root/Milvus` 已改为强密码（仅记录在本机 `/root/milvus_wsl_credentials.txt`），无凭据请求被拒绝；`kb_docs` 持久化集合（4 条示例数据）保留。
- 采用 **systemd 托管**（`milvus-standalone.service`，已 enable），支持开机自启、自动重启、journal 日志与标准启停；重启后空闲常驻内存约 0.23 GB，`/opt/milvus` 约 1.2 GB。
- 关键运维命令：`wsl -u root systemctl {status|start|stop|restart} milvus-standalone`、`wsl -u root journalctl -u milvus-standalone -f`、`curl -fsS http://127.0.0.1:9091/healthz`。