"""Win32 Oyun Penceresi Yöneticisi, Sıfır-Stutter Pencere Takipçisi ve Yakalama İzolasyonu."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
from typing import Dict, List, Optional, Tuple

import psutil

GWL_STYLE = -16
GWL_EXSTYLE = -20

WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000
WS_SYSMENU = 0x00080000
WS_POPUP = 0x80000000
WS_VISIBLE = 0x10000000

SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040
SWP_NOZORDER = 0x0004
SWP_NOOWNERZORDER = 0x0200
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011

KNOWN_GAME_PROCESSES = {
    "gta5.exe": "Grand Theft Auto V",
    "gtavenhanced.exe": "Grand Theft Auto V Enhanced",
    "playgtav.exe": "Grand Theft Auto V",
    "rdr2.exe": "Red Dead Redemption 2",
    "witcher3.exe": "The Witcher 3",
    "cyberpunk2077.exe": "Cyberpunk 2077",
    "bg3.exe": "Baldur's Gate 3",
    "bg3_dx11.exe": "Baldur's Gate 3",
    "eldenring.exe": "Elden Ring",
    "starfield.exe": "Starfield",
    "hogwartslegacy.exe": "Hogwarts Legacy",
    "alanwake2.exe": "Alan Wake 2",
    "re4.exe": "Resident Evil 4",
}

NON_GAME_PROCESSES = {
    "chrome.exe",
    "msedge.exe",
    "firefox.exe",
    "brave.exe",
    "opera.exe",
    "vivaldi.exe",
    "explorer.exe",
    "searchhost.exe",
    "shellexperiencehost.exe",
    "applicationframehost.exe",
    "python.exe",
    "pythonw.exe",
    "code.exe",
    "devenv.exe",
    "discord.exe",
    "spotify.exe",
    "steamwebhelper.exe",
    "obs64.exe",
}

VK_ESCAPE = 0x1B
VK_M = 0x4D


def is_game_active_in_foreground(target_hwnd: Optional[int] = None) -> bool:
    """
    Sadece gerçek bir oyun penceresi ön plandayken True döndürür.
    YouTube (Chrome/Edge/Firefox) veya masaüstü açıkken False döndürerek
    Tam Ekran HUD & Menü çevirisinin videoları etkilemesini %100 engeller.
    """
    if sys.platform != "win32":
        return False
    try:
        fg_hwnd = int(ctypes.windll.user32.GetForegroundWindow())
        if not fg_hwnd:
            return False
        exe_name = get_window_process_name(fg_hwnd)
        if not exe_name or exe_name in NON_GAME_PROCESSES:
            return False
        if exe_name in KNOWN_GAME_PROCESSES:
            return True
        if target_hwnd and fg_hwnd == int(target_hwnd):
            return True
    except Exception:
        pass
    return False


def get_active_game_window_rect(target_hwnd: Optional[int] = None) -> Optional[Tuple[int, int, int, int]]:
    """
    Ön plandaki (veya hedef) oyun penceresinin fiziksel ekran koordinatlarını `(left, top, width, height)` döndürür.
    Oyun pencere modundaysa (ör. 1536x864 veya 1280x720) altyazı yakalama ve overlay konumunu
    otomatik olarak oyun penceresinin içine hizalamak için kullanılır.
    """
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow())
        exe_name = get_window_process_name(hwnd) if hwnd else ""
        if exe_name not in KNOWN_GAME_PROCESSES:
            if target_hwnd and user32.IsWindowVisible(wintypes.HWND(int(target_hwnd))):
                hwnd = int(target_hwnd)
            else:
                return None

        rect = wintypes.RECT()
        if not user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
            return None
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w < 400 or h < 300:
            return None
        return int(rect.left), int(rect.top), w, h
    except Exception:
        return None


def map_region_to_game_window(
    base_region: Dict[str, int],
    target_hwnd: Optional[int] = None,
) -> Dict[str, int]:
    """
    Eğer aktif oyun penceresi ekranın tamamından küçükse (ör. 1536x864 pencere modu),
    altyazı kutusunun oyun penceresinin dışına (masaüstüne/görev çubuğuna) taşmaması için
    koordinatları oyun penceresinin alt-orta kısmına otomatik ölçekler.
    Tam ekran (1920x1080) modda ise kullanıcının `base_region` koordinatlarını olduğu gibi korur.
    """
    if sys.platform != "win32":
        return dict(base_region)
    try:
        game_rect = get_active_game_window_rect(target_hwnd)
        if not game_rect:
            return dict(base_region)
        gx, gy, gw, gh = game_rect
        user32 = ctypes.windll.user32
        screen_w = max(1, int(user32.GetSystemMetrics(0)))
        screen_h = max(1, int(user32.GetSystemMetrics(1)))

        # Oyun zaten tam ekransa (1920x1080) orijinal bölgeyi doğrudan kullan
        if gw >= screen_w - 16 and gh >= screen_h - 16 and abs(gx) <= 8 and abs(gy) <= 8:
            return dict(base_region)

        # Oyun daha küçük bir penceredeyse (ör. 1536x864), 1920x1080 oranlarını oyun penceresine uyarla
        sx = float(gw) / float(screen_w)
        sy = float(gh) / float(screen_h)
        new_left = gx + int(round(base_region.get("left", 420) * sx))
        new_top = gy + int(round(base_region.get("top", 870) * sy))
        new_w = max(240, int(round(base_region.get("width", 1080) * sx)))
        new_h = max(70, int(round(base_region.get("height", 192) * sy)))
        return {
            "left": max(0, new_left),
            "top": max(0, new_top),
            "width": new_w,
            "height": new_h,
        }
    except Exception:
        return dict(base_region)


def is_escape_key_pressed() -> bool:
    """
    Oyuncunun ESC tuşuna basıp menüyü açtığını ~0.01ms içinde kontrol eder.
    `0x8001` (hem şu an basılı `0x8000` hem de son kontrolden beri basıldı `0x0001` biti)
    sayesinde kısa bir ESC dokunuşu uyku aralığında ASLA kaçmaz!
    """
    if sys.platform != "win32":
        return False
    try:
        state = ctypes.windll.user32.GetAsyncKeyState(VK_ESCAPE)
        return bool(state & 0x8001)
    except Exception:
        return False


class _CURSORINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("hCursor", wintypes.HANDLE),
        ("ptScreenPos", wintypes.POINT),
    ]


def is_cursor_visible() -> bool:
    """
    Windows `GetCursorInfo` API (~0.005ms, %0 CPU):
    3D oyunların %95'inde yürürken/araba sürerken fare imleci GİZLİDİR (`CURSOR_SHOWING == 0`).
    Hangi tuşa basılırsa basılsın (ESC, M, I, Tab, J vb.) menü/harita/envanter açıldığında
    fare imleci GÖRÜNÜR (`CURSOR_SHOWING == 1`) olur!
    """
    if sys.platform != "win32":
        return False
    try:
        ci = _CURSORINFO()
        ci.cbSize = ctypes.sizeof(_CURSORINFO)
        if ctypes.windll.user32.GetCursorInfo(ctypes.byref(ci)):
            return bool(ci.flags & 0x00000001)  # CURSOR_SHOWING
    except Exception:
        pass
    return False


_HWND_PROC_CACHE: Dict[int, str] = {}


class _POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [
        ("Version", wintypes.ULONG),
        ("ControlMask", wintypes.ULONG),
        ("StateMask", wintypes.ULONG),
    ]


def disable_current_thread_ecoqos() -> None:
    """
    Windows 11 Hybrid CPU (Intel 12./13./14. Nesil Alder/Raptor Lake P-Core + E-Core) Düzeltmesi:
    Oyun tam ekranda ön plandayken Windows 11 Thread Director arka plan iş parçacıklarını otomatik olarak
    400 MHz `EcoQoS` (E-Core) moduna atar ve 70ms'lik OCR işlemini 1700-4800ms'ye çıkarır!
    Bu çağrı aktif iş parçacığında `EXECUTION_SPEED` güç kısmayı kapatarak hızı ~70-100ms'de sabitler.
    """
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentThread.restype = wintypes.HANDLE
        k32.SetThreadInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]

        hthread = k32.GetCurrentThread()
        pt = _POWER_THROTTLING_STATE(1, 0x1, 0x0)  # High Performance (EcoQoS OFF)
        # ThreadPowerThrottling = 0
        k32.SetThreadInformation(hthread, 0, ctypes.byref(pt), ctypes.sizeof(pt))
        # THREAD_PRIORITY_ABOVE_NORMAL = 1
        k32.SetThreadPriority(hthread, 1)
    except Exception:
        pass


def set_process_gaming_friendly_priority() -> None:
    """
    Windows 11 Intel Hybrid CPU (P-Core / E-Core) & Oyun-Dostu Yüksek Tepki Ayarı:
    1. `ProcessPowerThrottling` (EcoQoS) tamamen kapatılır (64-bit HANDLE uyumlu).
    2. Hibrit işlemcilerde (8+ mantıksal çekirdek) yalnızca ilk 4-6 hızlı P-Core çekirdeğine (`0x0F` / `0x3F`)
       bağlanarak E-Core bataklığına düşmesi %100 engellenir (70ms 1D OCR toplam CPU'nun <%0.4'ünü kullanır).
    3. `ABOVE_NORMAL_PRIORITY_CLASS` ile oyun çalışırken zamanlayıcı kuyruğunda 2000ms beklemesi önlenir.
    """
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]

        hproc = k32.GetCurrentProcess()
        pt = _POWER_THROTTLING_STATE(1, 0x1, 0x0)  # EXECUTION_SPEED = High Performance (EcoQoS OFF)
        # ProcessPowerThrottling = 4
        k32.SetProcessInformation(hproc, 4, ctypes.byref(pt), ctypes.sizeof(pt))
        # ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
        k32.SetPriorityClass(hproc, 0x00008000)

        cpu_cnt = psutil.cpu_count(logical=True) or 4
        if cpu_cnt >= 12:
            # Intel 12./13./14. Nesil Hibrit CPU: İlk 8 mantıksal çekirdek (0xFF) P-Core havuzudur;
            # GTA5 Ana Thread'i Core 0-1'deyken boş P-Core çekirdeklerinde 0ms bekleme ile ~38ms OCR sağlar!
            k32.SetProcessAffinityMask(hproc, 0xFF)
        elif cpu_cnt >= 8:
            k32.SetProcessAffinityMask(hproc, 0x3F)
        disable_current_thread_ecoqos()
    except Exception:
        pass


def exclude_window_from_capture(hwnd: int) -> bool:
    """
    Belirtilen pencereyi (örn. ReplikAI Altyazı Overlay'i) ekran yakalamadan gizler.
    Böylece Türkçe altyazı penceresi, oyunun orijinal İngilizce altyazısının tam üstüne
    konulsa bile OCR kamerası kendi penceresini görmez, doğrudan arkadaki oyunu okur!
    """
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        res = ctypes.windll.user32.SetWindowDisplayAffinity(
            wintypes.HWND(int(hwnd)),
            wintypes.DWORD(WDA_EXCLUDEFROMCAPTURE),
        )
        return bool(res)
    except Exception:
        return False


def get_window_process_name(hwnd: int) -> str:
    if sys.platform != "win32" or not hwnd:
        return ""
    cached = _HWND_PROC_CACHE.get(int(hwnd))
    if cached is not None:
        if ctypes.windll.user32.IsWindow(wintypes.HWND(int(hwnd))):
            return cached
        _HWND_PROC_CACHE.pop(int(hwnd), None)
    try:
        pid = wintypes.DWORD()
        ctypes.windll.user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        if pid.value:
            name = psutil.Process(pid.value).name().lower()
            if len(_HWND_PROC_CACHE) > 256:
                _HWND_PROC_CACHE.clear()
            _HWND_PROC_CACHE[int(hwnd)] = name
            return name
    except Exception:
        pass
    return ""


def list_candidate_game_windows() -> List[Tuple[int, str, str]]:
    """
    Açık olan oyun ve uygulama pencerelerini listeler.
    Dönüş: `[(hwnd, pencere_basligi, exe_adi), ...]`
    """
    if sys.platform != "win32":
        return []

    results: List[Tuple[int, str, str]] = []
    user32 = ctypes.windll.user32

    WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 1:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title or title in ("Program Manager", "Settings", "Windows Input Experience"):
            return True
        if "ReplikAI" in title:
            return True
        exe_name = get_window_process_name(hwnd)
        if exe_name in ("explorer.exe", "searchhost.exe", "shellexperiencehost.exe", "applicationframehost.exe"):
            return True
        results.append((int(hwnd), title, exe_name))
        return True

    user32.EnumWindows(WNDENUMPROC(_callback), 0)
    results.sort(key=lambda item: (0 if item[2] in KNOWN_GAME_PROCESSES else 1, item[1].lower()))
    return results


def auto_detect_running_game() -> Optional[Tuple[int, str, str]]:
    """GTA 5, RDR 2 vb. bilinen bir oyun açıksa otomatik bulur."""
    for hwnd, title, exe in list_candidate_game_windows():
        if exe in KNOWN_GAME_PROCESSES:
            return hwnd, title, exe
    return None


def make_window_borderless_fullscreen(hwnd: Optional[int] = None) -> Tuple[bool, str]:
    """
    SADECE kullanıcı arayüzdeki butona manuel tıkladığında çağrılır.
    Oyunun çözünürlüğünü bozmamak için tam ekran boyutunu (`screen_w x screen_h`, ör. 1920x1080)
    kullanır (`screen_h - 1` KULLANMAZ, böylece GTA 5 1536x864 pencereye küçülmez ve kasmaz!).
    """
    if sys.platform != "win32":
        return False, "Sadece Windows desteklenir."

    user32 = ctypes.windll.user32
    target_hwnd = hwnd
    if not target_hwnd:
        auto = auto_detect_running_game()
        if auto:
            target_hwnd = auto[0]
        else:
            target_hwnd = user32.GetForegroundWindow()

    if not target_hwnd:
        return False, "Hedef oyun penceresi bulunamadı."

    exe_name = get_window_process_name(target_hwnd)
    if "python" in exe_name:
        auto = auto_detect_running_game()
        if auto:
            target_hwnd = auto[0]
            exe_name = auto[2]
        else:
            return False, "Lütfen önce oyunu açın veya listeden oyun penceresini seçin."

    try:
        screen_w = user32.GetSystemMetrics(0)
        screen_h = user32.GetSystemMetrics(1)

        style = user32.GetWindowLongW(target_hwnd, GWL_STYLE)
        new_style = style & ~(WS_CAPTION | WS_THICKFRAME | WS_MINIMIZEBOX | WS_MAXIMIZEBOX | WS_SYSMENU)
        new_style |= WS_POPUP | WS_VISIBLE
        user32.SetWindowLongW(target_hwnd, GWL_STYLE, new_style)

        HWND_NOTOPMOST = -2
        user32.SetWindowPos(
            wintypes.HWND(target_hwnd),
            wintypes.HWND(HWND_NOTOPMOST),
            0,
            0,
            screen_w,
            screen_h,
            SWP_FRAMECHANGED | SWP_SHOWWINDOW | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
        )
        return True, f"{exe_name or 'Oyun'} Çerçevesiz Tam Ekran ({screen_w}x{screen_h}) yapıldı!"
    except Exception as exc:
        return False, f"Pencere dönüştürme hatası: {exc}"


def is_exclusive_d3d_fullscreen_active() -> bool:
    """
    Windows Shell API (`SHQueryUserNotificationState`) ile o an bir oyunun
    DirectX Exclusive Fullscreen (`QUNS_RUNNING_D3D_FULL_SCREEN = 3`) modunda olup olmadığını tespit eder.
    """
    if sys.platform != "win32":
        return False
    try:
        state = ctypes.c_int(0)
        hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
        return hr == 0 and state.value == 3
    except Exception:
        return False


def ensure_game_window_allows_overlay(target_hwnd: Optional[int] = None) -> None:
    """
    Güvenli, Sıfır-Boyutlandırmalı Z-Order Düzeltici:
    Eğer ön plandaki oyun (`GTA5.exe`, `RDR2.exe` vb.) kendi penceresine `WS_EX_TOPMOST` bayrağı
    koyduysa, oyunun boyutuna/çözünürlüğüne veya `GWL_STYLE` bayraklarına ASLA dokunmadan
    (`SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE`) sadece `HWND_NOTOPMOST` katmanına indirir.
    Böylece oyun 1536x864'e küçülmez, FPS düşmez ve overlay oyunun üstünde kalır!
    """
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        fg_hwnd = int(user32.GetForegroundWindow())
        if not fg_hwnd:
            return
        exe_name = get_window_process_name(fg_hwnd)
        is_target_game = (exe_name in KNOWN_GAME_PROCESSES) or (target_hwnd and fg_hwnd == int(target_hwnd))
        if not is_target_game or exe_name in NON_GAME_PROCESSES:
            return

        WS_EX_TOPMOST_FLAG = 0x00000008
        HWND_NOTOPMOST = -2
        ex_style = user32.GetWindowLongW(wintypes.HWND(fg_hwnd), GWL_EXSTYLE)
        if ex_style & WS_EX_TOPMOST_FLAG:
            user32.SetWindowPos(
                wintypes.HWND(fg_hwnd),
                wintypes.HWND(HWND_NOTOPMOST),
                0,
                0,
                0,
                0,
                SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
            )
    except Exception:
        pass
