"""Validate private Windows ACLs without changing existing directory permissions."""

import ctypes
from ctypes import wintypes


def check_windows_acl(path):
    # Loaded only on Windows. Reject broad grants instead of rewriting an
    # existing folder's permissions, which could contain unrelated user files.
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.c_void_p
    api.OpenProcessToken.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
    ]
    api.OpenProcessToken.restype = wintypes.BOOL
    api.GetTokenInformation.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        pointer,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    api.GetTokenInformation.restype = wintypes.BOOL
    api.ConvertSidToStringSidW.argtypes = [pointer, ctypes.POINTER(pointer)]
    api.ConvertSidToStringSidW.restype = wintypes.BOOL
    api.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        ctypes.c_int,
        wintypes.DWORD,
        ctypes.POINTER(pointer),
        pointer,
        ctypes.POINTER(pointer),
        pointer,
        ctypes.POINTER(pointer),
    ]
    api.GetNamedSecurityInfoW.restype = wintypes.DWORD
    api.GetAce.argtypes = [pointer, wintypes.DWORD, ctypes.POINTER(pointer)]
    api.GetAce.restype = wintypes.BOOL
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.LocalFree.argtypes = [pointer]
    kernel.LocalFree.restype = pointer
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    def sid_text(sid):
        value = pointer()
        if not api.ConvertSidToStringSidW(sid, ctypes.byref(value)):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            return ctypes.wstring_at(value)
        finally:
            kernel.LocalFree(value)

    token = wintypes.HANDLE()
    if not api.OpenProcessToken(
        kernel.GetCurrentProcess(), 0x0008, ctypes.byref(token)
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        size = wintypes.DWORD()
        api.GetTokenInformation(token, 1, None, 0, ctypes.byref(size))
        buffer = ctypes.create_string_buffer(size.value)
        if not api.GetTokenInformation(token, 1, buffer, size, ctypes.byref(size)):
            raise ctypes.WinError(ctypes.get_last_error())
        current_user = sid_text(pointer.from_buffer(buffer).value)
    finally:
        kernel.CloseHandle(token)

    owner, acl, descriptor = pointer(), pointer(), pointer()
    result = api.GetNamedSecurityInfoW(
        str(path),
        1,
        5,
        ctypes.byref(owner),
        None,
        ctypes.byref(acl),
        None,
        ctypes.byref(descriptor),
    )
    if result:
        raise ctypes.WinError(result)
    owners = {current_user, "S-1-5-18", "S-1-5-32-544"}  # SYSTEM, Administrators
    allowed = owners | {"S-1-3-4"}  # OWNER RIGHTS, safe only after checking owner.
    try:
        if not owner or sid_text(owner) not in owners or not acl:
            raise ValueError(
                "日历数据目录或文件的所有者/访问权限不安全，请选择新的私有目录"
            )
        # ACL header: revision, reserved, size, ACE count, reserved.
        count = ctypes.c_ushort.from_address(acl.value + 4).value
        for index in range(count):
            ace = pointer()
            if not api.GetAce(acl, index, ctypes.byref(ace)):
                raise ctypes.WinError(ctypes.get_last_error())
            kind = ctypes.c_ubyte.from_address(ace.value).value
            flags = ctypes.c_ubyte.from_address(ace.value + 1).value
            if kind in (1, 6, 10, 12):  # deny ACE cannot broaden access
                continue
            # Only ordinary ACCESS_ALLOWED_ACE is needed for private app data.
            # Unknown conditional/object grants fail closed.
            sid = sid_text(ace.value + 8) if kind == 0 else None
            # Inherit-only grants must also be private: SQLite creates sibling
            # WAL/SHM files later. CREATOR OWNER applies to their checked owner.
            creator_owner = sid == "S-1-3-0" and flags & 0x08
            if kind != 0 or (sid not in allowed and not creator_owner):
                raise ValueError(
                    "日历数据目录或文件允许其他账户访问，请选择新的私有目录；原权限未修改"
                )
    finally:
        kernel.LocalFree(descriptor)
