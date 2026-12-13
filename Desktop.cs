using System;
using System.IO;
using System.Windows.Forms;
using System.Reflection;
using System.Runtime.InteropServices;
using Microsoft.Web.WebView2.WinForms;
using Microsoft.Web.WebView2.Core;

class Desktop {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode)]
    static extern IntPtr LoadLibrary(string name);
    [DllImport("user32.dll")]
    static extern bool SetProcessDPIAware();

    [STAThread]
    static int Main(string[] args) {
        Console.OutputEncoding=new System.Text.UTF8Encoding(false);
        Console.InputEncoding=new System.Text.UTF8Encoding(false);
        string sdk = args[0];
        AppDomain.CurrentDomain.AssemblyResolve += (sender,e) => {
            string n = new AssemblyName(e.Name).Name;
            if(n!="Microsoft.Web.WebView2.WinForms" && n!="Microsoft.Web.WebView2.Core") return null;
            return Assembly.LoadFrom(Path.Combine(sdk,n+".dll"));
        };
        if(LoadLibrary(Path.Combine(sdk,"WebView2Loader.dll"))==IntPtr.Zero) return 2;
        SetProcessDPIAware();
        Application.EnableVisualStyles();
        return Run(args[1],args[2]);
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    static int Run(string html, string profile) {
        var form = new Form {Text="SANZO-RVC-Live · 实时变声器", Width=1080, Height=850,
            MinimumSize=new System.Drawing.Size(365,480), StartPosition=FormStartPosition.CenterScreen,
            BackColor=System.Drawing.Color.FromArgb(9,15,35)};
        var web=new WebView2 {Dock=DockStyle.Fill,Visible=false};
        form.Controls.Add(web);
        int code=1;
        form.Shown += async (sender,ev) => {
            try {
                var env=await CoreWebView2Environment.CreateAsync(null,profile);
                await web.EnsureCoreWebView2Async(env);
                var core=web.CoreWebView2;
                core.Settings.AreDefaultContextMenusEnabled=false;
                core.Settings.AreDevToolsEnabled=false;
                core.NewWindowRequested += (s,e)=>{e.Handled=true;};
                bool loading=true;
                core.NavigationStarting += (s,e)=>{
                    e.Cancel=!loading;
                    loading=false;
                };
                core.ProcessFailed += (s,e)=>{code=3;form.Close();};
                core.WebMessageReceived += (s,e)=>{
                    if(e.Source!="about:blank") return;
                    Console.WriteLine(e.WebMessageAsJson);
                    Console.Out.Flush();
                };
                core.NavigateToString(File.ReadAllText(html).Replace("const embedded=false","const embedded=true"));
                web.Visible=true;
                code=0;
                while(!form.IsDisposed) {
                    string line=await System.Threading.Tasks.Task.Run(()=>Console.ReadLine());
                    if(line==null) {form.Close();break;}
                    core.PostWebMessageAsJson(line);
                }
            } catch(Exception ex) {
                Console.Error.WriteLine(ex.Message);
                code=4;
                form.Close();
            }
        };
        Application.Run(form);
        return code;
    }
}
