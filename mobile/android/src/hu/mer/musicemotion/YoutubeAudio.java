package hu.mer.musicemotion;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.List;
import java.util.Map;

import org.schabi.newpipe.extractor.MediaFormat;
import org.schabi.newpipe.extractor.NewPipe;
import org.schabi.newpipe.extractor.ServiceList;
import org.schabi.newpipe.extractor.downloader.Downloader;
import org.schabi.newpipe.extractor.downloader.Request;
import org.schabi.newpipe.extractor.downloader.Response;
import org.schabi.newpipe.extractor.exceptions.AgeRestrictedContentException;
import org.schabi.newpipe.extractor.exceptions.ContentNotAvailableException;
import org.schabi.newpipe.extractor.exceptions.GeographicRestrictionException;
import org.schabi.newpipe.extractor.exceptions.PaidContentException;
import org.schabi.newpipe.extractor.exceptions.PrivateContentException;
import org.schabi.newpipe.extractor.exceptions.ReCaptchaException;
import org.schabi.newpipe.extractor.exceptions.SignInConfirmNotBotException;
import org.schabi.newpipe.extractor.exceptions.YoutubeMusicPremiumContentException;
import org.schabi.newpipe.extractor.stream.AudioStream;
import org.schabi.newpipe.extractor.stream.DeliveryMethod;
import org.schabi.newpipe.extractor.stream.StreamInfo;

/**
 * YouTube-videó hangsávjának letöltése a telefonon (a telefon saját internetkapcsolatán).
 * A felhős szervert a YouTube bot-gyanúsnak veszi, a telefont nem – ezért a letöltés itt történik,
 * és a szerver már a kész hangfájlt kapja. Android-független (sima Java), így gépen is tesztelhető.
 * A kinyeréshez a NewPipeExtractor könyvtárat használja (GPL-3.0).
 */
public final class YoutubeAudio {
    public static final int MAX_SECONDS = 15 * 60;
    public static final long MAX_BYTES = 60L * 1024 * 1024;
    private static final String USER_AGENT =
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0";
    private static final int CHUNK = 1024 * 1024;  // a YouTube a nagy, egyben kért letöltést lassítja
    private static boolean initialized = false;

    public interface Progress {
        void update(String stage, int percent);
    }

    /** Felhasználónak szóló, magyar hibaüzenet. */
    public static final class Failure extends Exception {
        public Failure(String message, Throwable cause) {
            super(message, cause);
        }
    }

    public static final class Result {
        public final File file;
        public final String title;
        public final long seconds;

        Result(File file, String title, long seconds) {
            this.file = file;
            this.title = title;
            this.seconds = seconds;
        }
    }

    private YoutubeAudio() {
    }

    public static boolean isYoutubeUrl(String url) {
        if (url == null) return false;
        String u = url.trim().toLowerCase();
        return u.matches("^(https?://)?([a-z0-9-]+\\.)*(youtube\\.com|youtu\\.be)(/.*)?$");
    }

    private static synchronized void init() {
        if (!initialized) {
            NewPipe.init(new HttpDownloader());
            initialized = true;
        }
    }

    public static Result fetch(String url, File dir, Progress progress) throws Failure {
        String clean = url == null ? "" : url.trim();
        if (!clean.startsWith("http")) clean = "https://" + clean;
        if (!isYoutubeUrl(clean)) {
            throw new Failure("Ez nem YouTube-link. Az appban YouTube-linket adhatsz meg "
                + "(pl. https://www.youtube.com/watch?v=… vagy https://youtu.be/…); más forrásnál töltsd fel a fájlt.", null);
        }
        init();
        progress.update("A videó adatainak lekérése…", 2);
        StreamInfo info;
        try {
            info = StreamInfo.getInfo(ServiceList.YouTube, clean);
        } catch (AgeRestrictedContentException e) {
            throw new Failure("Ez a videó korhatáros, bejelentkezés nélkül nem tölthető le. Válassz másik videót.", e);
        } catch (PrivateContentException e) {
            throw new Failure("Ez a videó privát, nem tölthető le.", e);
        } catch (GeographicRestrictionException e) {
            throw new Failure("Ez a videó ebben az országban nem érhető el.", e);
        } catch (PaidContentException | YoutubeMusicPremiumContentException e) {
            throw new Failure("Ez fizetős (Premium) tartalom, nem tölthető le.", e);
        } catch (ContentNotAvailableException e) {
            throw new Failure("A videó nem érhető el (törölték, vagy hibás a link).", e);
        } catch (SignInConfirmNotBotException | ReCaptchaException e) {
            throw new Failure("A YouTube most ellenőrzést kér erről a hálózatról. Próbáld később, "
                + "más hálózaton (pl. mobilnet), vagy töltsd fel a dalt fájlként.", e);
        } catch (IOException e) {
            throw new Failure("Nincs internetkapcsolat, vagy a YouTube nem válaszol. Ellenőrizd a netet, és próbáld újra.", e);
        } catch (Exception e) {
            throw new Failure("A videó adatait nem sikerült kiolvasni (a YouTube gyakran változik). "
                + "Próbáld újra, vagy töltsd fel a dalt fájlként.", e);
        }
        if (info.getDuration() > MAX_SECONDS) {
            throw new Failure("A videó hosszabb 15 percnél (" + (info.getDuration() / 60) + " perc). Válassz rövidebbet.", null);
        }
        AudioStream stream = pickStream(info.getAudioStreams());
        if (stream == null) {
            throw new Failure("Ehhez a videóhoz nem található letölthető hangsáv.", null);
        }
        File target = new File(dir, "youtube_audio.m4a");
        try {
            download(stream.getContent(), target, progress);
        } catch (Failure e) {
            throw e;
        } catch (IOException e) {
            target.delete();
            throw new Failure("A letöltés megszakadt (gyenge vagy megszakadt internet). Próbáld újra.", e);
        }
        return new Result(target, info.getName(), info.getDuration());
    }

    /** M4A (AAC) hang, egyben letölthető; a legkisebb bitráta is bőven elég az elemzéshez. */
    static AudioStream pickStream(List<AudioStream> streams) {
        AudioStream best = null;
        for (AudioStream s : streams) {
            if (s.getFormat() != MediaFormat.M4A || !s.isUrl() || s.getDeliveryMethod() != DeliveryMethod.PROGRESSIVE_HTTP) {
                continue;
            }
            if (s.getAudioTrackType() != null && !"ORIGINAL".equals(s.getAudioTrackType().name())) continue;
            if (best == null || s.getAverageBitrate() < best.getAverageBitrate()) best = s;
        }
        return best;
    }

    private static void download(String url, File target, Progress progress) throws IOException, Failure {
        long total = -1;
        long done = 0;
        try (OutputStream out = new FileOutputStream(target)) {
            while (total < 0 || done < total) {
                HttpURLConnection c = (HttpURLConnection) new URL(url).openConnection();
                c.setRequestProperty("User-Agent", USER_AGENT);
                c.setRequestProperty("Range", "bytes=" + done + "-" + (done + CHUNK - 1));
                c.setConnectTimeout(20000);
                c.setReadTimeout(30000);
                int code = c.getResponseCode();
                if (code != 206 && code != 200) {
                    throw new IOException("HTTP " + code);
                }
                if (total < 0) {
                    String range = c.getHeaderField("Content-Range");  // bytes 0-1048575/3456789
                    total = range != null && range.contains("/") ? Long.parseLong(range.substring(range.lastIndexOf('/') + 1).trim())
                        : c.getContentLengthLong();
                    if (total > MAX_BYTES) throw new Failure("A hangsáv túl nagy a letöltéshez.", null);
                }
                try (InputStream in = c.getInputStream()) {
                    byte[] buf = new byte[64 * 1024];
                    int n;
                    while ((n = in.read(buf)) > 0) {
                        out.write(buf, 0, n);
                        done += n;
                    }
                }
                c.disconnect();
                if (code == 200) break;  // a szerver egyben küldte
                progress.update("Hang letöltése a telefonra…", (int) Math.min(99, 5 + 94 * done / Math.max(total, 1)));
            }
        }
    }

    /** A NewPipeExtractor HTTP-kérései HttpURLConnectionnel (Androidon és gépen is működik). */
    static final class HttpDownloader extends Downloader {
        @Override
        public Response execute(Request request) throws IOException, ReCaptchaException {
            HttpURLConnection c = (HttpURLConnection) new URL(request.url()).openConnection();
            c.setRequestMethod(request.httpMethod());
            c.setConnectTimeout(20000);
            c.setReadTimeout(30000);
            c.setRequestProperty("User-Agent", USER_AGENT);
            for (Map.Entry<String, List<String>> h : request.headers().entrySet()) {
                c.setRequestProperty(h.getKey(), String.join(", ", h.getValue()));
            }
            byte[] body = request.dataToSend();
            if (body != null) {
                c.setDoOutput(true);
                try (OutputStream out = c.getOutputStream()) {
                    out.write(body);
                }
            }
            int code = c.getResponseCode();
            if (code == 429) {
                throw new ReCaptchaException("reCaptcha Challenge requested", request.url());
            }
            InputStream in = code >= 400 ? c.getErrorStream() : c.getInputStream();
            String text = "";
            if (in != null) {
                try (InputStream stream = in) {
                    text = new String(readAll(stream), "UTF-8");
                }
            }
            Map<String, List<String>> headers = new java.util.HashMap<>();
            for (Map.Entry<String, List<String>> h : c.getHeaderFields().entrySet()) {
                if (h.getKey() != null) headers.put(h.getKey(), h.getValue());  // a null kulcs a státuszsor
            }
            return new Response(code, c.getResponseMessage(), headers, text, c.getURL().toString());
        }

        private static byte[] readAll(InputStream in) throws IOException {
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            byte[] buf = new byte[16 * 1024];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            return out.toByteArray();
        }
    }
}
