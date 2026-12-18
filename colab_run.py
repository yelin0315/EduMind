# ===== EduMind UI 실행 — Colab 셀 하나에 붙여 넣고 실행 =====
import glob, os, subprocess, sys, time, urllib.request, zipfile
from google.colab import drive, output

if not os.path.exists('/content/drive/MyDrive'):
    drive.mount('/content/drive')

BASE = '/content/drive/MyDrive/산대특'
APP = f'{BASE}/edumind_ui'

# ① 앱 파일 준비 (zip만 올렸으면 자동으로 압축 해제)
if not os.path.exists(f'{APP}/app.py'):
    zips = sorted(glob.glob(f'{BASE}/edumind_ui*.zip'))
    if not zips:
        raise SystemExit(f'❌ {BASE} 안에 edumind_ui.zip 이 없습니다. Drive에 먼저 올려 주세요.')
    with zipfile.ZipFile(zips[-1]) as z:
        z.extractall(BASE)

print('[1] 필요한 파일 확인')
ok = True
for need in [f'{APP}/app.py', f'{APP}/edumind_core.py', f'{BASE}/.env', f'{BASE}/chroma_kmooc_db/chroma.sqlite3']:
    exists = os.path.exists(need)
    ok &= exists
    print(('   ✅ ' if exists else '   ❌ 없음: ') + need)
if not ok:
    raise SystemExit('❌ 위에서 "없음"으로 나온 파일을 먼저 채워 주세요.')

# ② 라이브러리 설치
print('[2] 라이브러리 설치 중 (3~5분)...')
r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', f'{APP}/requirements.txt'],
                   capture_output=True, text=True)
if r.returncode != 0:
    print(r.stderr[-3000:])
    raise SystemExit('❌ 설치 오류입니다. 위 메시지를 그대로 보내 주세요.')

# ③ 에이전트 코어 단독 테스트 (여기서 오류가 나면 원인이 그대로 보입니다)
print('[3] 에이전트 코어 불러오기 테스트 (처음엔 bge-m3 다운로드로 2~3분)...')
env = dict(os.environ, EDUMIND_DATA_DIR=BASE, PYTHONUNBUFFERED='1')
r = subprocess.run([sys.executable, '-c', 'import edumind_core; print("IMPORT_OK")'],
                   cwd=APP, env=env, capture_output=True, text=True)
print(r.stdout[-1500:])
if 'IMPORT_OK' not in r.stdout:
    print(r.stderr[-4000:])
    raise SystemExit('❌ 코어 로드 오류입니다. 위 메시지를 그대로 보내 주세요.')

# ④ Streamlit 실행
print('[4] Streamlit 실행 중...')
subprocess.run(['pkill', '-f', 'streamlit run app.py'])
log = open('/content/streamlit.log', 'w')
subprocess.Popen(
    [sys.executable, '-m', 'streamlit', 'run', 'app.py',
     '--server.port', '8501', '--server.headless', 'true',
     '--server.enableCORS', 'false', '--server.enableXsrfProtection', 'false'],
    cwd=APP, env=env, stdout=log, stderr=subprocess.STDOUT)

for _ in range(60):
    try:
        if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=2).read() == b'ok':
            break
    except Exception:
        time.sleep(2)
else:
    print(open('/content/streamlit.log').read()[-3000:])
    raise SystemExit('❌ Streamlit이 켜지지 않았습니다. 위 로그를 그대로 보내 주세요.')

# ⑤ 접속 (Colab 자체 주소 — 외부 터널 필요 없음)
print('[5] ✅ 실행 완료! 아래 주소를 클릭하세요 (같은 구글 계정 브라우저에서 열림)')
print('   ', output.eval_js('google.colab.kernel.proxyPort(8501)'))
output.serve_kernel_port_as_iframe(8501, height=900)
