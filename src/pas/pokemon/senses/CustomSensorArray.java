package src.pas.pokemon.senses;


// SYSTEM IMPORTS


// JAVA PROJECT IMPORTS
import edu.bu.pas.pokemon.agents.senses.SensorArray;
import edu.bu.pas.pokemon.core.Battle.BattleView;
import edu.bu.pas.pokemon.core.Move.MoveView;
import edu.bu.pas.pokemon.core.Pokemon.PokemonView;
import edu.bu.pas.pokemon.core.Team.TeamView;
import edu.bu.pas.pokemon.core.enums.NonVolatileStatus;
import edu.bu.pas.pokemon.core.enums.Stat;
import edu.bu.pas.pokemon.core.enums.Type;
import edu.bu.pas.pokemon.core.enums.Height;
import edu.bu.pas.pokemon.linalg.Matrix;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Random;


public class CustomSensorArray
    extends SensorArray
{

    // TODO: make fields if you want!

    public CustomSensorArray()
    {
        // TODO: intialize those fields if you make any!
    }

    public Matrix getSensorValues(final BattleView state, final MoveView action)
    {
        // TODO: Convert a BattleView and a MoveView into a row-vector containing measurements for every sense
        // you want your neural network to have. This method should be called if your model is a q-based model

        Matrix features = Matrix.zeros(1, 64);
        int col = 0;
        TeamView team1 = state.getTeam1View();
        TeamView team2 = state.getTeam2View();
        PokemonView active1 = team1.getActivePokemonView();
        PokemonView active2 = team2.getActivePokemonView();
        col = fillPokemon(features, col, active1);
        col = fillPokemon(features, col, active2);
        col = fillTeam(features, col, team1);
        col = fillTeam(features, col, team2);
        col = fillAction(features, col, action);
        col = fillTypes(features, col, active1);
        col = fillTypes(features, col, active2);
        col = fillSpeeds(features, col, active1, active2);
        col = fillActionExtra(features, col, action, active1);
        while(col < 64)
        {
            features.set(0, col, 0d);
            col++;
        }
        return features;
    }

    private int fillTypes(Matrix features, int startCol, PokemonView pokemon)
    {
        int col = startCol;
        Type t1 = pokemon.getCurrentType1();
        Type t2 = pokemon.getCurrentType2();
        Height h = pokemon.getHeight();
        features.set(0, col++, t1 == null ? 0d : t1.ordinal());
        features.set(0, col++, t2 == null ? 0d : t2.ordinal());
        features.set(0, col++, h == null ? 0d : h.ordinal());
        return col;
    }

    private int fillSpeeds(Matrix features, int startCol, PokemonView p1, PokemonView p2)
    {
        int col = startCol;
        features.set(0, col++, p1.getCurrentStat(Stat.SPD));
        features.set(0, col++, p2.getCurrentStat(Stat.SPD));
        return col;
    }

    private int fillPokemon(Matrix features, int startCol, PokemonView pokemon)
    {
        double initHp = pokemon.getInitialStat(Stat.HP);
        double curHp = pokemon.getCurrentStat(Stat.HP);
        double hpRatio = initHp > 0 ? curHp / initHp : 0d;
        int col = startCol;
        features.set(0, col++, hpRatio);
        features.set(0, col++, curHp);
        features.set(0, col++, pokemon.getLevel());
        features.set(0, col++, pokemon.getNonVolatileStatus().ordinal());
        List<Stat> stats = Arrays.asList(Stat.ATK, Stat.DEF, Stat.SPD, Stat.SPATK, Stat.SPDEF, Stat.ACC, Stat.EVASIVE);
        for(Stat stat : stats)
        {
            features.set(0, col++, pokemon.getStatMultiplier(stat));
        }
        features.set(0, col++, pokemon.getFlagCounters().length > 0 ? Arrays.stream(pokemon.getFlagCounters()).sum() : 0);
        features.set(0, col++, pokemon.getNonVolatileStatusCounters().length > 0 ? Arrays.stream(pokemon.getNonVolatileStatusCounters()).sum() : 0);
        features.set(0, col++, pokemon.getSubstitute() != null ? 1d : 0d);
        return col;
    }

    private int fillTeam(Matrix features, int startCol, TeamView team)
    {
        int col = startCol;
        features.set(0, col++, team.size());
        features.set(0, col++, team.getActivePokemonIdx());
        features.set(0, col++, team.getLastDamageTaken());
        features.set(0, col++, team.getNumLightScreenTurnsRemaining());
        features.set(0, col++, team.getNumReflectTurnsRemaining());
        MoveView lastMove = team.getLastMoveView();
        if(lastMove != null)
        {
            features.set(0, col++, valueOrZero(lastMove.getPower()));
            features.set(0, col++, valueOrZero(lastMove.getAccuracy()));
            features.set(0, col++, lastMove.getPriority());
            features.set(0, col++, lastMove.getCriticalHitRatio());
        }
        else
        {
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
        }
        return col;
    }

    private int fillAction(Matrix features, int startCol, MoveView action)
    {
        int col = startCol;
        if(action != null)
        {
            features.set(0, col++, valueOrZero(action.getPower()));
            features.set(0, col++, valueOrZero(action.getAccuracy()));
            features.set(0, col++, action.getPriority());
            features.set(0, col++, action.getCriticalHitRatio());
            features.set(0, col++, action.getNumDisabledTurnsRemaining());
        }
        else
        {
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
        }
        return col;
    }

    private int fillActionExtra(Matrix features, int startCol, MoveView action, PokemonView active)
    {
        int col = startCol;
        if(action != null)
        {
            features.set(0, col++, action.getCategory().ordinal());
            features.set(0, col++, valueOrZero(action.getPP()));
            Type type = action.getType();
            features.set(0, col++, type == null ? 0d : type.ordinal());
            double maxPower = 0d;
            double avgAcc = 0d;
            col = fillMoveStats(features, col, maxPower, avgAcc, active);
        }
        else
        {
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
            features.set(0, col++, 0d);
        }
        return col;
    }

    private int fillMoveStats(Matrix features, int startCol, double maxPower, double avgAcc, PokemonView active)
    {
        double maxP = maxPower;
        double accSum = 0d;
        int accCount = 0;
        if(active != null)
        {
            List<MoveView> moves = active.getAvailableMoves();
            if(moves != null)
            {
                for(MoveView mv : moves)
                {
                    if(mv.getPower() != null)
                    {
                        maxP = Math.max(maxP, mv.getPower());
                    }
                    if(mv.getAccuracy() != null)
                    {
                        accSum += mv.getAccuracy();
                        accCount += 1;
                    }
                }
            }
        }
        double avgA = accCount > 0 ? accSum / accCount : avgAcc;
        int col = startCol;
        features.set(0, col++, maxP);
        features.set(0, col++, avgA);
        return col;
    }

    private double valueOrZero(Integer value)
    {
        return value == null ? 0d : value.doubleValue();
    }

}
