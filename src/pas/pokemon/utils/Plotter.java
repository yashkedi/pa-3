package edu.bu.pas.pokemon.utils;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import javax.imageio.ImageIO;

public class Plotter
{
    public static void plot(String path)
    {
        if(path == null || path.isEmpty())
        {
            return;
        }
        List<Double> xs = new ArrayList<>();
        List<Double> ys = new ArrayList<>();
        try(BufferedReader br = new BufferedReader(new FileReader(path)))
        {
            String line;
            while((line = br.readLine()) != null)
            {
                if(line.contains("after cycle=") && line.contains("avg(utility)="))
                {
                    try
                    {
                        String cleaned = line.replace("after cycle=", "").replace("avg(utility)=", "").replace("avg(num_wins)=", "");
                        String[] parts = cleaned.trim().split("\\s+");
                        if(parts.length >= 2)
                        {
                            double x = Double.parseDouble(parts[0]);
                            double y = Double.parseDouble(parts[1]);
                            xs.add(x);
                            ys.add(y);
                        }
                    } catch(Exception ignored) {}
                }
            }
        } catch(IOException e)
        {
            return;
        }
        if(xs.isEmpty())
        {
            return;
        }
        double minX = xs.stream().mapToDouble(Double::doubleValue).min().orElse(0d);
        double maxX = xs.stream().mapToDouble(Double::doubleValue).max().orElse(1d);
        double minY = ys.stream().mapToDouble(Double::doubleValue).min().orElse(0d);
        double maxY = ys.stream().mapToDouble(Double::doubleValue).max().orElse(1d);
        if(maxX == minX)
        {
            maxX += 1d;
        }
        if(maxY == minY)
        {
            maxY += 1d;
        }
        int width = 800;
        int height = 400;
        int margin = 50;
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setColor(Color.WHITE);
        g.fillRect(0, 0, width, height);
        g.setColor(Color.LIGHT_GRAY);
        g.drawRect(margin, margin, width - 2 * margin, height - 2 * margin);
        g.setColor(Color.BLUE);
        g.setStroke(new BasicStroke(2f));
        for(int i = 1; i < xs.size(); i++)
        {
            int x1 = margin + (int)((xs.get(i - 1) - minX) / (maxX - minX) * (width - 2 * margin));
            int y1 = height - margin - (int)((ys.get(i - 1) - minY) / (maxY - minY) * (height - 2 * margin));
            int x2 = margin + (int)((xs.get(i) - minX) / (maxX - minX) * (width - 2 * margin));
            int y2 = height - margin - (int)((ys.get(i) - minY) / (maxY - minY) * (height - 2 * margin));
            g.drawLine(x1, y1, x2, y2);
        }
        g.dispose();
        try
        {
            File out = new File(path + ".png");
            ImageIO.write(img, "png", out);
        } catch(IOException ignored) {}
    }
}
