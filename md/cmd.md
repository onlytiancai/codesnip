nginx 配置了哪些域名

    sudo nginx -T 2>/dev/null | grep -E '^\s*server_name'

crontab

    systemctl is-active cron
    sudo grep CRON /var/log/syslog | grep -i thread_pool
    sudo journalctl -u cron --since yesterday --no-pager

ls
    # 查看文件最后修改时间
    ls -l --time-style=long-iso .env
    # 查看文件最后访问时间
    ls -lu --time-style=long-iso .env

端口测试

    nc -zvw2 192.168.1.100 8080

启动带 cdp 的chrome

    /Applications/Google\ Chrome.app/Contents/MacOS/Google\ Chrome --remote-debugging-port=9222 --user-data-dir=/Users/huhao/chrome-profile-for-ai

查看端口

    # mac
    netstat -anp tcp | grep LISTEN

    # 查看 udb 绑定端口
    sudo ss -unlp
    # 查看 tcp 监听端口
    sudo ss -tnlp

启动 ttyd 共享终端

    ttyd -i "$(tailscale ip -4)" -p 7681  -W tmux new-session -A -s claude

抓网页转换成 markdown

    node ~/src/codesnip/node/html-to-md/src/index.js -u https://hacker-podcast.agi.li/episode/2026-10-30|python -m rich.markdown -

查看单词

    python /Users/huhao/src/codesnip/python/ai/024-cet4/scripts/cet4.py

vmstat 1 看磁盘压力

    wa 是 CPU 的 I/O wait 百分比。
    - wa 接近 0：CPU 基本没有明显等待 I/O。
    - wa 持续较高：系统可能存在 I/O 等待。
    - wa 高，同时磁盘 await 和 aqu-sz 也高：比较像磁盘瓶颈。
    注意：wa 高不一定完全是磁盘造成的，还要排查 NFS、存储网络等 I/O 问题。

iostat 看磁盘压力

    $ iostat -xz 1| awk 'NF>10&&$1!~/loop/ {printf "%-10s %10s %10s %10s %10s %10s %10s %10s %10s\n", $1,$2,$3,$6,$8,$9,$12,$22,$23}'
    Device            r/s      rkB/s    r_await        w/s      wkB/s    w_await     aqu-sz      %util
    md2              0.00       0.00       0.08       0.00       0.04      18.23       0.00       0.00
    md3           3504.25   88473.13       0.11    7280.56  112517.60       0.06       0.09      35.37
    nvme0n1        489.43   19383.66       0.12    3667.67   43200.71       0.07       0.31       9.47
    nvme1n1       1286.19   31270.63       0.11    4146.51   72018.13       0.07       0.44      15.49
    nvme2n1        491.20   19381.78       0.12    4151.50   72018.11       0.07       0.35      10.45
    nvme3n1       1283.11   31216.55       0.11    3662.88   43200.87       0.07       0.40      14.67

多进程并行

    $ seq 1 1000 | xargs -n 1 -P 10 -I {} python worker.py {}
    
    $ cat ranges.txt
    1 100
    101 200
    201 300
    ...
    901 1000
    $ cat ranges.txt | xargs -n 2 -P 10 ./worker.sh

按第三列倒序排，第三列是浮点数字

    sort -k3,3nr file.txt

claude 滚动条修复

    /tui default
    /tui fullscreen
    /terminal-setup

复制 screen 输出的文本

    screen -S session_name -X hardcopy -h /tmp/screen.log

screen 日志

    screen -S hao -X logfile /tmp/my_screen.log
    screen -S hao -X log on
    tail -f /tmp/my_screen.log
    screen -S hao -X log off
测试 ollama API

    curl -s http://localhost:11434/api/generate \
      -d '{
        "model": "s2021008840/hy-mt2:1.8b",
        "prompt": "Translate Chinese to English: 我喜欢人工智能。",
        "stream": false
      }' | jq -r '.response'

curl 
    # 去掉代理使用 curl
    curl -s --noproxy '*' http://localhost:11434/api/tags
    # 指定 host
    curl -k --resolve baidu.com:443:127.0.0.1 https://baidu.com/lua_test

duckdb 把csv转parquet

    COPY (
        SELECT
            id::BIGINT AS id,
            parent_id::BIGINT AS parent_id,
            is_parent::TINYINT AS is_parent,
            file_id::INTEGER AS file_id
        FROM read_csv(
            '202611.csv',
            header = false,
            columns = {
                'id': 'BIGINT',
                'parent_id': 'BIGINT',
                'is_parent': 'TINYINT',
                'file_id': 'INTEGER'
            }
        )
    ) TO '202611.parquet'
    (FORMAT PARQUET, COMPRESSION ZSTD);

jsonl 处理

    jq 'select(.id==517115)|.data' out.jsonl

git 撤回最近一次提交里的一个文件

    # 撤回最后一次 commit，保留暂存区
    git reset --soft HEAD~1

    # 将不想提交的文件从暂存区移除
    git restore --staged 文件名

gocryptfs 加密文件夹

    sudo apt update
    sudo apt install gocryptfs

    gocryptfs -version
    ls -l /dev/fuse

    mkdir -p ~/secret.encrypted
    mkdir -p ~/secret.mount

    gocryptfs -init ~/secret.encrypted

    gocryptfs ~/secret.encrypted ~/secret.mount
    gocryptfs -i 10m ~/secret.encrypted ~/secret.mount

    echo "My secret information" > ~/secret.mount/password.txt
    mkdir ~/secret.mount/private
    echo "Sensitive data" > ~/secret.mount/private/data.txt

    fusermount3 -u ~/secret.mount

    vim ~/.bash_logout
    # Automatically unmount gocryptfs on logout
    if mountpoint -q "$HOME/secret.mount"; then
        fusermount3 -u "$HOME/secret.mount"
    fi

python uv

    curl -LsSf https://astral.sh/uv/install.sh | sh
    uv self update
    uv init
    uv python install 3.12
    uv python pin 3.12

    uv python list --only-installed

    uv add numpy pandas matplotlib
    uv add --dev pytest ruff
    uv tree
    uv remove pandas
    uv sync
    uv pip list
    uv pip freeze

    uv run python main.py
    uv run pytest
    uv run ruff check .

    uv venv
    uv venv --python 3.12
    source .venv/bin/activate
    deactivate

    uv add requests # 项目管理模式，会维护项目依赖声明；
    uv pip install requests # pip 兼容模式，主要用于直接管理虚拟环境中的包。

    uv tool list
    uv tool install ruff
    uv tool uninstall ruff
    uvx ruff check .

ssh 禁止密码登录

    sudo vim /etc/ssh/sshd_config

    PasswordAuthentication no
    KbdInteractiveAuthentication no
    PubkeyAuthentication yes
    PermitEmptyPasswords no

    sudo sshd -t
    sudo sshd -T | grep -E 'passwordauthentication|kbdinteractiveauthentication|pubkeyauthentication'
    sudo systemctl restart ssh

带进度多进程压缩

    pv largefile.csv | pigz -p $(nproc) > compressed.csv.gz

给 ssh 私钥加密码，减少密钥泄漏被利用风险

    ssh-keygen -p -f ~/.ssh/id_rsa
    ssh-keygen -p -f ~/.ssh/id_ed25519

ZeroTier 使用

    ip -d link show ztwfuexqwn
    ps aux | grep -Ei 'vpn|wireguard|zerotier|tailscale|openvpn|sing-box|clash|mihomo'
    ip route
    ip rule
    ethtool -i ztwfuexqwn

    sudo zerotier-cli status
    sudo zerotier-cli listnetworks
    sudo zerotier-cli peers
    sudo zerotier-cli info
    sudo zerotier-cli join <NETWORK_ID>
    sudo zerotier-cli leave <NETWORK_ID>


卸载 ZeroTier

    sudo systemctl stop zerotier-one
    sudo systemctl disable zerotier-one
    sudo apt purge zerotier-one -y
    sudo apt autoremove -y
    sudo rm -rf /var/lib/zerotier-one
    pgrep -a zerotier
    ip link show | grep -i zt
    systemctl status zerotier-one

find 

    # 排除某些目录名
    find ./ -type d -name "node_modules" -prune -o -name "*.md" -print
    # 排除某目录
    find . -path ./server -prune -o -path ./node_modules -prune -o -name '*.md'

    # 打印和删除 30 天之前的文件
    find /var/log/nginx/ -type f -mtime +30 -print
    find /var/log/nginx/ -type f -mtime +30 -delete

ufw
    sudo ufw allow 22
    sudo ufw allow from 1.1.1.1 to any port 9200,9300 proto tcp

certbot

    sudo apt install certbot
    sudo apt install python3-certbot-nginx -y
    sudo certbot plugins
    sudo certbot --nginx    
    sudo ls /etc/letsencrypt/live/
    sudo certbot certificates
    sudo certbot renew --dry-run
    sudo systemctl status certbot.timer
    sudo systemctl status certbot.service
    apt list --installed 2>/dev/null | grep certbot

nginx 设置密码

    sudo apt install apache2-utils
    sudo htpasswd -c /etc/nginx/.htpasswd admin 
    sudo htpasswd /etc/nginx/.htpasswd user2

    # nginx 配置
    auth_basic "Restricted Access";
    auth_basic_user_file /etc/nginx/.htpasswd;

nginx proxy

    server {
        listen 80;
        server_name epub.qing.ihuhao.com;

        auth_basic "Restricted Access";
        auth_basic_user_file /etc/nginx/.htpasswd;

        access_log  /var/log/nginx/epub.log;
        error_log  /var/log/nginx/epub.log error;

        location / {
            proxy_pass http://127.0.0.1:3002;

            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
        }
    }

tcpdump

    # 发送端抓包
    sudo tcpdump -i any -nn 'udp and dst host <接收端IP> and dst port 8125'
    # 接收端抓包
    sudo tcpdump -i any -nn -A udp port 8125
    sudo tcpdump -i any -nn 'udp and dst port 8125'
    sudo tcpdump -i any -nn 'host <发送端公网IP> and udp port 8125'

statsD 测试发送

    echo "test.counter:1|c" | nc -u -w1 192.168.1.100 8125

路由查看

    ip route get 124.237.177.164

iptables
    
    # 是否有丢包
    sudo iptables -vnL INPUT --line-numbers

docker

    sudo apt update
    sudo apt install -y docker.io docker-compose-v2

    sudo systemctl enable --now docker
    docker --version
    docker compose version    

    sudo docker compose up -d
    sudo docker compose ps
    sudo docker logs -f graphite
    docker exec -it graphite bash

apt-get 自动更新锁问题检查

    sudo tail -100 /var/log/apt/term.log
    sudo tail -100 /var/log/unattended-upgrades/unattended-upgrades.log

    ps -p 1038256 -o pid,ppid,stat,etime,time,%cpu,%mem,cmd

    sudo lsof /var/lib/dpkg/lock-frontend
    sudo lsof /var/lib/dpkg/lock

    sudo systemctl stop unattended-upgrades
    sudo apt-get -f install
    sudo dpkg --configure -a
    sudo apt-get update

    sudo systemctl status unattended-upgrades
    sudo systemctl disable --now unattended-upgrades

    ps -o pid,ppid,stat,wchan:32,cmd -p 948435,142761
    sudo cat /proc/948435/status | grep -E 'State|SigPnd|ShdPnd'
    sudo cat /proc/948435/wchan
    sudo pstree -ap 948435
    systemctl list-jobs
    sudo systemctl --failed

    sudo systemctl cat nginx.service
    sudo systemctl show nginx.service \
      -p Type \
      -p NotifyAccess \
      -p TimeoutStartUSec \
      -p ExecStart \
      -p MainPID \
      -p ActiveState \
      -p SubState
查看日志

    sudo journalctl -u unattended-upgrades --since "7 days ago"

打包不压缩

    tar -cvf backup.tar /home/user/data 

ssh-agent

    eval "$(ssh-agent -s)"
    ssh-add ~/.ssh/id_rsa
    ssh-add ~/.ssh/id_ed25519
    ssh-add -l
    ssh-add -L
    ssh-add -d ~/.ssh/id_ed25519 # 删除
    ssh-add -D # 删除所有
    echo $SSH_AUTH_SOCK
    export SSH_AUTH_SOCK=/tmp/ssh-XXXXXX/agent.12345

    
mysql 查看库和表的大小

    SELECT
        table_schema AS database_name,
        ROUND(SUM(data_length) / 1024 / 1024, 2) AS data_size_mb,
        ROUND(SUM(index_length) / 1024 / 1024, 2) AS index_size_mb,
        ROUND(SUM(data_length + index_length) / 1024 / 1024, 2) AS total_size_mb,
        COUNT(*) AS table_count
    FROM information_schema.tables
    GROUP BY table_schema
    ORDER BY SUM(data_length + index_length) DESC;

    SELECT
        table_name,
        engine,
        table_rows,
        ROUND(data_length / 1024 / 1024, 2) AS data_size_mb,
        ROUND(index_length / 1024 / 1024, 2) AS index_size_mb,
        ROUND((data_length + index_length) / 1024 / 1024, 2) AS total_size_mb
    FROM information_schema.tables
    WHERE table_schema = 'db_prod'
    ORDER BY (data_length + index_length) DESC;

git 误提交文件

    # 方法一: 彻底删除这次提交记录
    # 1. 回退最近一次提交，但保留工作区文件改动
    git reset HEAD~1

    # 2. 恢复误提交文件到上一次提交的状态
    git restore 路径/文件名

    # 3. 重新提交其他需要保留的改动
    git add .
    git commit -m "重新提交正确的改动"

    # 4. 强制推送到远程
    git push --force-with-lease

    # 方法二：只撤销这个文件的改动，保留提交记录
    # 恢复文件到上一个提交的状态
    git restore --source=HEAD~1 -- 路径/文件名

    # 提交恢复操作
    git add 路径/文件名
    git commit -m "Revert accidental file changes"

    # 推送
    git push

    # 方案一会改写远程 Git 历史。如果其他人已经拉取了这个 Commit，可能需要协调他们同步分支，避免产生冲突。共享分支、主分支尤其要谨慎。

临时禁用外键

    SET FOREIGN_KEY_CHECKS = 0;

    TRUNCATE TABLE login_history;
    TRUNCATE TABLE core_session;

    SET FOREIGN_KEY_CHECKS = 1;

cat + zcat

    for f in /var/log/nginx/access-*; do
        [ -f "$f" ] || continue
        case "$f" in
            *.gz) zcat "$f" ;;
            *) cat "$f" ;;
        esac
    done | wc -l

revoke mysql 权限

    REVOKE SELECT ON mydb.* FROM 'test_user'@'localhost';

升级 nginx

    sudo apt install curl gnupg2 ca-certificates lsb-release ubuntu-keyring
    curl https://nginx.org/keys/nginx_signing.key | gpg --dearmor \
        | sudo tee /usr/share/keyrings/nginx-archive-keyring.gpg >/dev/null
    gpg --dry-run --quiet --no-keyring --import --import-options import-show /usr/share/keyrings/nginx-archive-keyring.gpg

    #To set up the apt repository for stable nginx packages, run the following command:
    echo "deb [signed-by=/usr/share/keyrings/nginx-archive-keyring.gpg] \
    https://nginx.org/packages/ubuntu `lsb_release -cs` nginx" \
        | sudo tee /etc/apt/sources.list.d/nginx.list

    # If you would like to use mainline nginx packages, run the following command instead:
    echo "deb [signed-by=/usr/share/keyrings/nginx-archive-keyring.gpg] \
    https://nginx.org/packages/mainline/ubuntu `lsb_release -cs` nginx" \
        | sudo tee /etc/apt/sources.list.d/nginx.list

    # Set up repository pinning to prefer our packages over distribution-provided ones:
    echo -e "Package: *\nPin: origin nginx.org\nPin: release o=nginx\nPin-Priority: 900\n" \
        | sudo tee /etc/apt/preferences.d/99nginx

    sudo apt update
   
    # 查看 Nginx 候选安装版本, Installed：当前已安装的版本。 Candidate：APT 默认选择安装或升级的版本。
    apt policy nginx
    apt-cache madison nginx

    sudo apt install --simulate nginx

mysql group 逗号分割

    SELECT
        group_id,
        GROUP_CONCAT(name SEPARATOR ',') AS name_list
    FROM user
    GROUP BY group_id;

docker 

    #查看 docker 容器入口
    docker inspect name --format '{{json .Config.Entrypoint}}'
    docker top nam 

    docker exec -it name java -XshowSettings:properties -version 2>&1 | grep -E 'os.arch|java.version|java.vendor'

    # 查看文件改动
    docker diff name

markdown 转 html

    pandoc input.md -o output.html

查看 mp4 信息

    ffprobe -v error \
    -show_entries format=filename,duration,size,bit_rate,format_name \
    -show_entries stream=index,codec_name,codec_type,width,height,r_frame_rate,avg_frame_rate,bit_rate,pix_fmt \
    -of json input.mp4

nginx 静态子目录

        location /static/ {
            alias /data/www/static/;
            index index.html;
            autoindex off;
            try_files $request_filename =404;
        }

mysql 性能诊断账号，只能查看，不能修改

    -- 1. 创建专用诊断账号（建议限制来源 IP 段，例如内网或跳板机网段）
    CREATE USER 'db_monitor'@'%' IDENTIFIED BY '请替换为高强度复杂密码';

    -- 2. 授予查看所有线程(SHOW PROCESSLIST) 和 InnoDB 状态(SHOW ENGINE INNODB STATUS) 的核心权限
    GRANT PROCESS ON *.* TO 'db_monitor'@'%';

    -- 3. 授予查看 performance_schema 统计数据的权限
    GRANT SELECT ON performance_schema.* TO 'db_monitor'@'%';

    -- 4. 授予查看复制状态（主从延迟排查）与系统变量（SHOW VARIABLES/STATUS）的权限
    GRANT REPLICATION CLIENT ON *.* TO 'db_monitor'@'%';

    -- 5. 允许在业务库中执行 EXPLAIN 和 SHOW CREATE TABLE（注意：不能直接给 SELECT 业务表，否则能读业务数据）
    GRANT SHOW VIEW ON *.* TO 'db_monitor'@'%';

    -- 6. 刷新权限使配置生效
    FLUSH PRIVILEGES;

    -- 禁用账号（锁定）：
    ALTER USER '用户名'@'主机名' ACCOUNT LOCK;
    -- 启用账号（解锁）：
    ALTER USER '用户名'@'主机名' ACCOUNT UNLOCK;
    -- 检查账号当前是否处于禁用状态
    SELECT user, host, account_locked FROM mysql.user WHERE user = '用户名';

linux 禁用启用账户

    # 1. 锁定密码（在 /etc/shadow 的密码哈希前加 '!'，禁用密码登录）
    sudo usermod -L username

    # 2. 设置账号过期时间为 1970-01-01（关键：同时阻止 SSH 公钥登录、sudo、cron 等所有认证方式）
    sudo usermod -e 1 username

    # 3. 强制踢出该用户当前已登录的在线会话和后台进程
    sudo pkill -9 -u username

    # 1. 解锁密码
    sudo usermod -U username

    # 2. 取消账号过期限制（设为空字符串表示永不过期）
    sudo usermod -e "" username

mysql 问题排查

    # 查锁持有者与等待者（带 IP:端口，可直接定位到应用进程）
    # LOCK_STATUS='GRANTED' 那行就是持锁者，HOST 即 IP:端口，在本机 ss -tnp | grep :端口 即可找到 PID。
    SELECT dl.ENGINE_TRANSACTION_ID AS trx_id, dl.LOCK_STATUS, dl.LOCK_MODE, dl.LOCK_DATA AS row_id,
           p.HOST AS ip_port, p.USER, t.PROCESSLIST_ID AS conn_id,
           TIMESTAMPDIFF(SECOND, trx.trx_started, NOW()) AS trx_age_sec,
           trx.trx_state, LEFT(trx.trx_query, 200) AS trx_query
    FROM performance_schema.data_locks dl
    JOIN performance_schema.threads t ON t.THREAD_ID = dl.THREAD_ID
    LEFT JOIN information_schema.PROCESSLIST p ON p.ID = t.PROCESSLIST_ID
    LEFT JOIN information_schema.innodb_trx trx ON trx.trx_id = dl.ENGINE_TRANSACTION_ID
    WHERE dl.OBJECT_SCHEMA = 'contactout' AND dl.LOCK_TYPE = 'RECORD'
    ORDER BY dl.LOCK_STATUS, trx_age_sec DESC
    LIMIT 100;

    # 查当前所有锁等待（轻量，data_lock_waits 只有实际等待才一行）
    SELECT COUNT(*) FROM performance_schema.data_lock_waits;

    # 查最耗时的语句（digest）
    # ⚠️ 单位陷阱：P_S 计时器是皮秒。/1e9 得到毫秒，/1e12 才是秒。写报告时务必用单一单位换算，否则会差 1000 倍。

    SELECT COUNT_STAR AS n,
           ROUND(SUM_TIMER_WAIT/1000000000000,1)  AS total_s,
           ROUND(AVG_TIMER_WAIT/1000000000000,3)  AS avg_s,
           ROUND(MAX_TIMER_WAIT/1000000000000,3)  AS max_s,
           SUM_ROWS_EXAMINED AS rows_examined,
           LEFT(DIGEST_TEXT, 200) AS query_text
    FROM performance_schema.events_statements_summary_by_digest
    WHERE SCHEMA_NAME IS NOT NULL
    ORDER BY SUM_TIMER_WAIT DESC
    LIMIT 30;


    # 查长事务
    SELECT trx_id, trx_state, TIMESTAMPDIFF(SECOND, trx_started, NOW()) AS age_sec,
           trx_rows_locked, trx_rows_modified, trx_isolation_level,
           trx_mysql_thread_id, LEFT(trx_query, 160) AS trx_query
    FROM information_schema.innodb_trx
    ORDER BY trx_rows_locked DESC LIMIT 10;

    # 查 I/O 等待分布
    SELECT EVENT_NAME, COUNT_STAR AS n,
           ROUND(SUM_TIMER_WAIT/1000000000000,1) AS total_wait_s,
           ROUND(AVG_TIMER_WAIT/1000000,3)       AS avg_us
    FROM performance_schema.events_waits_summary_global_by_event_name
    WHERE SUM_TIMER_WAIT > 0
    ORDER BY SUM_TIMER_WAIT DESC LIMIT 15;

logrotate 配置 nginx 日志

    vim /etc/logrotate.d/nginx

    /var/log/nginx/*.log {
        daily
        dateext
        dateformat -%Y%m%d
        rotate 30
        missingok
        notifempty
        compress
        delaycompress
        sharedscripts

        postrotate
            if [ -f /run/nginx.pid ]; then
                kill -USR1 $(cat /run/nginx.pid)
            fi
        endscript
    }

    logrotate -d /etc/logrotate.d/nginx
    logrotate -f /etc/logrotate.d/nginx

解密加密文件夹

    gocryptfs -i 10m ~/secret.encrypted ~/secret.mount
