package hu.mer.musicemotion;

import android.Manifest;
import android.app.Activity;
import android.app.DownloadManager;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.view.Window;
import android.webkit.CookieManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.URLUtil;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

import org.json.JSONObject;

/**
 * Az app a nyilvánosan futó webalkalmazást (Google Cloud Run) nyitja meg,
 * így a telefonon bárhonnan működik, ahol van internet – a gépnek nem kell futnia.
 * YouTube-linknél a hangot a telefon tölti le (YoutubeAudio), és az app teszi be a
 * weboldal feltöltőjébe: a felhős szervert a YouTube bot-gyanúsnak veszi, a telefont nem.
 * A szerver címe a res/values/strings.xml „server_url” értéke; a hibaoldalon
 * átírható (pl. helyi teszthez: http://192.168.x.x:8501).
 */
public class MainActivity extends Activity {
    private static final int REQ_FILE = 1001;
    private static final int REQ_AUDIO = 1002;
    private static final String UA_SUFFIX = " MusicEmotionAI-Android";
    private static final String PHONE_AUDIO_PATH = "/__mer_phone_audio__/";

    private WebView webView;
    private ValueCallback<Uri[]> fileCallback;
    private PermissionRequest pendingAudioReq;
    private SharedPreferences prefs;
    private volatile File phoneAudio;
    private volatile String phoneToken;
    private volatile boolean fetching = false;

    private String defaultUrl() {
        return getString(R.string.server_url);
    }

    private String serverUrl() {
        String saved = prefs.getString("server_url", "");
        return saved.isEmpty() ? defaultUrl() : saved;
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = getSharedPreferences("mer_app", MODE_PRIVATE);

        Window w = getWindow();
        w.setStatusBarColor(Color.parseColor("#0b0b0c"));
        w.setNavigationBarColor(Color.parseColor("#0b0b0c"));

        webView = new WebView(this);
        webView.setBackgroundColor(Color.parseColor("#0b0b0c"));
        setContentView(webView);

        WebSettings s = webView.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE);
        s.setUserAgentString(s.getUserAgentString() + UA_SUFFIX);
        CookieManager.getInstance().setAcceptThirdPartyCookies(webView, true);

        webView.addJavascriptInterface(new Bridge(), "AndroidBridge");

        webView.setWebViewClient(new WebViewClient() {
            @Override
            public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
                if (request.isForMainFrame()) {
                    showOfflinePage(String.valueOf(error.getDescription()));
                }
            }

            // Más oldalak a telefon böngészőjében nyílnak meg: az AndroidBridge csak a saját oldalunké
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri target = request.getUrl();
                String host = Uri.parse(serverUrl()).getHost();
                if (host != null && host.equalsIgnoreCase(target.getHost())) return false;
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, target));
                } catch (Exception ignored) {
                }
                return true;
            }

            // A telefonon letöltött YouTube-hang átadása a weboldalnak (ugyanarról a címről, így a JS elérheti)
            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                String path = request.getUrl().getPath();
                File file = phoneAudio;
                String token = phoneToken;
                if (path == null || !path.startsWith(PHONE_AUDIO_PATH) || file == null || token == null
                    || !path.equals(PHONE_AUDIO_PATH + token)) {
                    return null;
                }
                try {
                    Map<String, String> headers = new HashMap<>();
                    headers.put("Cache-Control", "no-store");
                    return new WebResourceResponse("audio/mp4", null, 200, "OK", headers, new FileInputStream(file));
                } catch (IOException e) {
                    return null;
                }
            }
        });

        // Letöltések (pl. „Prompt mentése”) a telefon Letöltések mappájába
        webView.setDownloadListener((url, userAgent, contentDisposition, mimeType, length) -> {
            try {
                String name = URLUtil.guessFileName(url, contentDisposition, mimeType);
                DownloadManager.Request req = new DownloadManager.Request(Uri.parse(url));
                req.setMimeType(mimeType);
                req.addRequestHeader("Cookie", CookieManager.getInstance().getCookie(url));
                req.addRequestHeader("User-Agent", userAgent);
                req.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
                req.setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, name);
                ((DownloadManager) getSystemService(DOWNLOAD_SERVICE)).enqueue(req);
                Toast.makeText(this, "Letöltés: " + name, Toast.LENGTH_SHORT).show();
            } catch (Exception e) {
                startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url)));
            }
        });

        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> cb, FileChooserParams params) {
                if (fileCallback != null) fileCallback.onReceiveValue(null);
                fileCallback = cb;
                Intent intent = params.createIntent();
                intent.setType("*/*");  // a hangfájlok MIME-típusa telefononként eltér
                try {
                    startActivityForResult(intent, REQ_FILE);
                } catch (Exception e) {
                    fileCallback = null;
                    return false;
                }
                return true;
            }

            @Override
            public void onPermissionRequest(PermissionRequest request) {
                if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                    request.grant(request.getResources());
                } else {
                    pendingAudioReq = request;
                    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, REQ_AUDIO);
                }
            }
        });

        webView.loadUrl(serverUrl());
    }

    private static String esc(String text) {
        return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "&#39;").replace("\"", "&quot;");
    }

    private void showOfflinePage(String reason) {
        String html = "<!doctype html><html><head><meta name='viewport' content='width=device-width,initial-scale=1'>"
            + "<style>body{background:#0b0b0c;color:#efeee8;font-family:sans-serif;padding:28px;margin:0;}"
            + "h2{color:#d4ff3a;margin-top:0;}p{color:#b9b8b1;line-height:1.5;}small{color:#77766f;}"
            + "input{width:100%;box-sizing:border-box;padding:12px;background:#151518;color:#efeee8;border:1px solid #232327;font-size:14px;margin:8px 0 12px;}"
            + "button{width:100%;padding:14px;border:none;border-radius:999px;background:#d4ff3a;color:#0b0b0c;font-weight:700;font-size:15px;margin-bottom:10px;}"
            + "button.alt{background:#151518;color:#efeee8;border:1px solid #232327;}"
            + "details{margin-top:26px;color:#b9b8b1;}summary{cursor:pointer;}"
            + "</style></head><body>"
            + "<h2>Music Emotion AI</h2>"
            + "<p>Nem sikerült elérni a szervert. Ellenőrizd, hogy van-e internet (Wi-Fi vagy mobilnet).</p>"
            + "<p>Ha az app egy ideje nem volt használva, a szerver alszik, és az első indítás 1–2 percig tarthat – próbáld újra.</p>"
            + "<button onclick='AndroidBridge.retry()'>Újrapróbálás</button>"
            + "<details><summary>Haladó: szerver címe</summary>"
            + "<p><small>Alapértelmezett: " + esc(defaultUrl()) + "<br>Hiba: " + esc(reason) + "</small></p>"
            + "<input id='u' value='" + esc(serverUrl()) + "' />"
            + "<button class='alt' onclick='AndroidBridge.saveAndRetry(document.getElementById(\"u\").value)'>Mentés és csatlakozás</button>"
            + "<button class='alt' onclick='AndroidBridge.resetUrl()'>Alapértelmezett cím visszaállítása</button>"
            + "</details></body></html>";
        webView.loadDataWithBaseURL(null, html, "text/html", "utf-8", null);
    }

    /** Állapotsáv a weboldal alján: folyamat (lime) vagy hiba (piros), bezárható. */
    private void showStatus(String text, int percent, boolean error) {
        String js = "(function(){var d=document.getElementById('mer-phone-status');"
            + "if(!d){d=document.createElement('div');d.id='mer-phone-status';document.body.appendChild(d);}"
            + "d.style.cssText='position:fixed;left:12px;right:12px;bottom:14px;z-index:99999;padding:14px 16px;"
            + "border-radius:10px;font:14px/1.45 sans-serif;box-shadow:0 6px 24px rgba(0,0,0,.5);'"
            + "+(" + error + "?'background:#3b1114;color:#ffd7d7;border:1px solid #ff5c5c;'"
            + ":'background:#12140c;color:#efeee8;border:1px solid #d4ff3a;');"
            + "d.innerHTML='';var t=document.createElement('div');t.textContent=" + JSONObject.quote(text) + ";d.appendChild(t);"
            + "if(" + (percent >= 0) + "){var b=document.createElement('div');b.style.cssText='height:4px;background:#2a2a30;margin-top:8px;border-radius:2px';"
            + "var f=document.createElement('div');f.style.cssText='height:4px;border-radius:2px;background:#d4ff3a;width:" + Math.max(0, percent) + "%';"
            + "b.appendChild(f);d.appendChild(b);}"
            + "if(" + error + "){var x=document.createElement('button');x.textContent='Bezárás';"
            + "x.style.cssText='margin-top:10px;padding:8px 14px;border:none;border-radius:999px;background:#ff5c5c;color:#0b0b0c;font-weight:700';"
            + "x.onclick=function(){d.remove();};d.appendChild(x);}})();";
        runOnUiThread(() -> webView.evaluateJavascript(js, null));
    }

    private void hideStatus() {
        runOnUiThread(() -> webView.evaluateJavascript(
            "(function(){var d=document.getElementById('mer-phone-status');if(d)d.remove();})();", null));
    }

    /** A letöltött fájl beadása a dal-feltöltőbe, mintha a felhasználó választotta volna ki. */
    private void injectIntoUploader(String token, String fileName) {
        String js = "(async function(){try{"
            + "var r=await fetch(" + JSONObject.quote(PHONE_AUDIO_PATH + token) + ",{cache:'no-store'});"
            + "if(!r.ok)throw new Error('HTTP '+r.status);"
            + "var b=await r.blob();var f=new File([b]," + JSONObject.quote(fileName) + ",{type:'audio/mp4'});"
            + "var inp=document.querySelector('.st-key-song_upload input[type=file]')||document.querySelector('input[type=file]');"
            + "if(!inp)throw new Error('no uploader');"
            + "var dt=new DataTransfer();dt.items.add(f);inp.files=dt.files;"
            + "inp.dispatchEvent(new Event('change',{bubbles:true}));"
            + "AndroidBridge.injected(true,'');}catch(e){AndroidBridge.injected(false,String(e));}})();";
        runOnUiThread(() -> webView.evaluateJavascript(js, null));
    }

    private static String safeFileName(String title) {
        String clean = title == null ? "" : title.replaceAll("[\\\\/:*?\"<>|\\r\\n]+", "_").trim();
        if (clean.length() > 80) clean = clean.substring(0, 80).trim();
        return (clean.isEmpty() ? "youtube_audio" : clean) + ".m4a";
    }

    public class Bridge {
        /** A weboldal hívja (Android appban, YouTube-linknél): a telefon tölti le a hangot. */
        @JavascriptInterface
        public void fetchYoutube(String url) {
            if (fetching) {
                showStatus("Már folyamatban van egy letöltés, várj, amíg befejeződik.", -1, true);
                return;
            }
            fetching = true;
            new Thread(() -> {
                try {
                    showStatus("A videó adatainak lekérése…", 2, false);
                    File dir = new File(getCacheDir(), "youtube");
                    dir.mkdirs();
                    YoutubeAudio.Result result = YoutubeAudio.fetch(url, dir,
                        (stage, percent) -> showStatus(stage, percent, false));
                    phoneAudio = result.file;
                    phoneToken = UUID.randomUUID().toString();
                    showStatus("Kész: " + result.title + " – betöltés az oldalba…", 100, false);
                    injectIntoUploader(phoneToken, safeFileName(result.title));
                } catch (YoutubeAudio.Failure f) {
                    showStatus(f.getMessage(), -1, true);
                } catch (Throwable t) {
                    showStatus("Váratlan hiba a letöltésnél. Próbáld újra, vagy töltsd fel a dalt fájlként.", -1, true);
                } finally {
                    fetching = false;
                }
            }).start();
        }

        /** A beadás eredménye a weboldalról. */
        @JavascriptInterface
        public void injected(boolean ok, String error) {
            if (ok) {
                hideStatus();
            } else {
                showStatus("A letöltött hangot nem sikerült betölteni az oldalba (" + error + "). Frissítsd az oldalt, és próbáld újra.", -1, true);
            }
        }

        @JavascriptInterface
        public void retry() {
            runOnUiThread(() -> webView.loadUrl(serverUrl()));
        }

        @JavascriptInterface
        public void saveAndRetry(String url) {
            String clean = url == null ? "" : url.trim();
            if (clean.equals(defaultUrl())) clean = "";
            prefs.edit().putString("server_url", clean).apply();
            retry();
        }

        @JavascriptInterface
        public void resetUrl() {
            prefs.edit().remove("server_url").apply();
            retry();
        }
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        if (req == REQ_FILE && fileCallback != null) {
            Uri[] results = WebChromeClient.FileChooserParams.parseResult(res, data);
            fileCallback.onReceiveValue(results);
            fileCallback = null;
            return;
        }
        super.onActivityResult(req, res, data);
    }

    @Override
    public void onRequestPermissionsResult(int req, String[] perms, int[] grants) {
        if (req == REQ_AUDIO && pendingAudioReq != null) {
            if (grants.length > 0 && grants[0] == PackageManager.PERMISSION_GRANTED) {
                pendingAudioReq.grant(pendingAudioReq.getResources());
            } else {
                pendingAudioReq.deny();
            }
            pendingAudioReq = null;
            return;
        }
        super.onRequestPermissionsResult(req, perms, grants);
    }

    @Override
    public void onBackPressed() {
        if (webView.canGoBack()) {
            webView.goBack();
        } else {
            super.onBackPressed();
        }
    }
}
