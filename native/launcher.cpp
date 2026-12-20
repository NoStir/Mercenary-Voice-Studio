#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <string>

static int fail(const wchar_t* text) {
    MessageBoxW(nullptr,text,L"Mercenary Voice Studio",MB_OK|MB_ICONERROR);
    return 1;
}

int WINAPI wWinMain(HINSTANCE,HINSTANCE,PWSTR args,int) {
    SetErrorMode(SEM_FAILCRITICALERRORS|SEM_NOGPFAULTERRORBOX|SEM_NOOPENFILEERRORBOX);
    wchar_t path[32768];
    DWORD n=GetModuleFileNameW(nullptr,path,32768);
    if(!n || n>=32768) return fail(L"Could not locate Voice Studio.");
    std::wstring base(path,n);
    base.resize(base.find_last_of(L'\\'));
    std::wstring studio=base+L"\\Studio";
    std::wstring runtime=studio+L"\\engine";
    std::wstring exe=runtime+L"\\pythonw.exe";
    std::wstring entry=studio+L"\\launch.pyw";
    for(const auto& file : {exe,entry,runtime+L"\\python314._pth",runtime+L"\\python314.dll",
          studio+L"\\characters\\voices.json",studio+L"\\model\\onnx\\adapted.onnx"}) {
        if(GetFileAttributesW(file.c_str())==INVALID_FILE_ATTRIBUTES)
            return fail(L"Some files are missing. Extract the entire ZIP before starting Voice Studio.");
    }
    SetEnvironmentVariableW(L"TCL_LIBRARY",(runtime+L"\\tcl\\tcl8.6").c_str());
    SetEnvironmentVariableW(L"TK_LIBRARY",(runtime+L"\\tcl\\tk8.6").c_str());
    SetEnvironmentVariableW(L"TCLLIBPATH",nullptr);
    std::wstring cmd=L"\""+exe+L"\" -I -B -X utf8 \""+entry+L"\"";
    if(!lstrcmpW(args,L"--check") || !lstrcmpW(args,L"--check-gpu"))
        cmd+=std::wstring(L" ")+args;
    STARTUPINFOW start{};
    start.cb=sizeof(start);
    PROCESS_INFORMATION pi{};
    if(!CreateProcessW(exe.c_str(),cmd.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW,
                       nullptr,runtime.c_str(),&start,&pi))
        return fail(L"Could not start the bundled runtime. Extract all files to a local folder and try again.");
    CloseHandle(pi.hThread);
    WaitForSingleObject(pi.hProcess,INFINITE);
    DWORD result=1;
    GetExitCodeProcess(pi.hProcess,&result);
    CloseHandle(pi.hProcess);
    return int(result);
}
