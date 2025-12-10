package src.pas.pokemon.rewards;


// SYSTEM IMPORTS


// JAVA PROJECT IMPORTS
import edu.bu.pas.pokemon.agents.rewards.RewardFunction;
import edu.bu.pas.pokemon.agents.rewards.RewardFunction.RewardType;
import edu.bu.pas.pokemon.core.Battle.BattleView;
import edu.bu.pas.pokemon.core.Move.MoveView;
import edu.bu.pas.pokemon.core.Pokemon.PokemonView;
import edu.bu.pas.pokemon.core.Team.TeamView;
import edu.bu.pas.pokemon.core.enums.Stat;


public class CustomRewardFunction
    extends RewardFunction
{

    public CustomRewardFunction()
    {
        super(RewardType.STATE); // currently configured to produce rewards as a function of the state
    }

    public double getLowerBound()
    {
        return -10d;
    }

    public double getUpperBound()
    {
        return 10d;
    }

    public double getStateReward(final BattleView state)
    {
        double reward = clip(healthDiff(state));
        Double terminal = terminalBonus(state);
        if(terminal != null)
        {
            reward = clip(reward + terminal);
        }
        return reward;
    }

    public double getStateActionReward(final BattleView state,
                                       final MoveView action)
    {
        double reward = getStateReward(state);
        if(action != null)
        {
            reward = clip(reward + 0.05 * valueOrZero(action.getPower()) / 50.0);
        }
        return reward;
    }

    public double getStateActionStateReward(final BattleView state,
                                            final MoveView action,
                                            final BattleView nextState)
    {
        double diff = clip(healthDiff(nextState) - healthDiff(state));
        Double terminal = terminalBonus(nextState);
        if(terminal != null)
        {
            diff = clip(diff + terminal);
        }
        diff = clip(diff + 2d * (healthDiff(nextState)));
        return diff;
    }

    private double healthDiff(final BattleView state)
    {
        double team1Health = teamHealthFraction(state.getTeam1View());
        double team2Health = teamHealthFraction(state.getTeam2View());
        return team1Health - team2Health;
    }

    private double teamHealthFraction(final TeamView team)
    {
        double current = 0d;
        double max = 0d;
        for(int i = 0; i < team.size(); i++)
        {
            PokemonView p = team.getPokemonView(i);
            double initHp = Math.max(0d, p.getInitialStat(Stat.HP));
            double curHp = Math.max(0d, p.getCurrentStat(Stat.HP));
            current += curHp;
            max += initHp;
        }
        if(max <= 0d)
        {
            return 0d;
        }
        return current / max;
    }

    private double clip(double value)
    {
        if(value > getUpperBound())
        {
            return getUpperBound();
        }
        if(value < getLowerBound())
        {
            return getLowerBound();
        }
        return value;
    }

    private Double terminalBonus(BattleView state)
    {
        if(state == null || !state.isOver())
        {
            return null;
        }
        boolean t1Alive = hasLiving(state.getTeam1View());
        boolean t2Alive = hasLiving(state.getTeam2View());
        if(t1Alive && !t2Alive)
        {
            return 5d;
        }
        if(t2Alive && !t1Alive)
        {
            return -5d;
        }
        return 0d;
    }

    private boolean hasLiving(final TeamView team)
    {
        for(int i = 0; i < team.size(); i++)
        {
            if(!team.getPokemonView(i).hasFainted())
            {
                return true;
            }
        }
        return false;
    }

    private double valueOrZero(Integer value)
    {
        return value == null ? 0d : value.doubleValue();
    }

}
